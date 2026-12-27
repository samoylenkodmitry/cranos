//! Daily-desktop zero-readback GPU compositor driven by [`cranos_runtime::compositor::CompositorScene`],
//! persistent free-list [`crate::vram_arbiter`] surfaces, and `sm_75` Turing compute kernels
//! (`ui_composite_rect`, `ui_frost_box_h`, `ui_frost_box_v_masked`).
//!
//! Architecture:
//! - Both `CpuReference` and `GpuTexturedQuad` backends execute the same scene & damage contract.
//! - Every window (and primary desktop background) retains its own VRAM texture inside
//!   `layout.ui_pool` (`0 MiB` LLM cost, disjoint from `gop_scratch`). Textures upload ONLY
//!   when `content_rev` changes; window moves, drags, raises, and sibling animations perform
//!   **zero uploads** and **zero Cranpose recompositions**.
//! - Presentation targets a 3-slot VRAM swapchain allocated atomically via
//!   `vram_arbiter::alloc_persistent_ui_bundle`. Allocation failures keep any active display
//!   mode intact and fall back cleanly to `CpuReference`.
//! - Capture readers (`/screen.bmp`, VNC, Cranshot, CranVR) acquire an opaque single-use
//!   [`CaptureLease`] pinning the live completed front slot immutable across concurrent flips,
//!   copying it once on demand into `fb.shadow` (cached by `visible_seq`). When capture is
//!   inactive, **zero PCIe readbacks** occur per frame.

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectSpec, BackdropGrant, BackdropGrantTable, BackdropRejectReason,
    DEFAULT_GLOBAL_SCRATCH_CAP_BYTES, MAX_CUMULATIVE_MARGIN_PX, ValidatedBackdropEffect,
};
use cranos_runtime::compositor::{
    CompositorBackendKind, CompositorScene, FrameSubmission, PixelRect, PlannedLayer,
    SWAPCHAIN_SLOTS, WindowMapSpec, WindowProvider,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::p99_u64;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    gpu_comp_clamp_backdrop_radius, gpu_comp_clip_layer_blit, gpu_comp_plan_work_scratch,
};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    GpuCompositorStatusSnapshot, write_gpu_compositor_status_json_into,
};
use cranos_runtime::vram_layout::TextureFootprint;
use cranos_runtime::wgpu_batch::{
    MAX_SCRATCH_RETAIN_BYTES, pack_pitched_bgra_to_u32, stage_rgba_pitched_into,
    trim_scratch_if_oversized,
};

/// One visible desktop layer supplied by `CranposeHost` in authoritative back-to-front z-order.
pub struct DesktopLayerInput<'a> {
    pub host_id: HostWindowId,
    pub node_id: u64,
    pub dst_x: i32,
    pub dst_y: i32,
    pub width: u32,
    pub height: u32,
    pub content_rev: u64,
    pub visible: bool,
    pub translucent: bool,
    pub opacity: u8,
    pub backdrop_blur_radius: u8,
    pub rgba: &'a [u8],
}

/// Result of attempting one daily-desktop GPU compositor pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuComposeOutcome {
    /// GPU compositor rendered and presented (or deferred `skipped_busy` keeping damage).
    Presented { skipped_busy: bool },
    /// No pending damage to paint on GPU.
    Idle,
    /// GPU unavailable, busy with LLM compute, forced to CPU, or allocation failed cleanly;
    /// caller should run the `CpuReference` path for this frame.
    UseCpuFallback,
}

struct RetainedVramTexture {
    width: u32,
    height: u32,
    pitch_bytes: u32,
    slice: UiVramSlice,
    uploaded_rev: u64,
}

struct RetainedWindowTexture {
    host_id: HostWindowId,
    backing_gen: u64,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    slice: UiVramSlice,
    last_seen_content_rev: u64,
}

struct PreparedLayerBacking {
    host_id: HostWindowId,
    width: u32,
    height: u32,
    pitch_bytes: u32,
    slice: UiVramSlice,
    content_rev: u64,
    uploaded_bytes: u64,
}

#[inline]
fn find_window_tex_idx(
    textures: &[RetainedWindowTexture],
    host_id: HostWindowId,
    backing_gen: u64,
) -> Option<usize> {
    textures
        .binary_search_by_key(&(host_id.0, backing_gen), |wt| {
            (wt.host_id.0, wt.backing_gen)
        })
        .ok()
}

fn insert_window_tex_sorted(textures: &mut Vec<RetainedWindowTexture>, wt: RetainedWindowTexture) {
    match textures.binary_search_by_key(&(wt.host_id.0, wt.backing_gen), |e| {
        (e.host_id.0, e.backing_gen)
    }) {
        Ok(idx) => textures[idx] = wt,
        Err(idx) => textures.insert(idx, wt),
    }
}

fn retire_window_tex_for(
    textures: &mut Vec<RetainedWindowTexture>,
    retire_out: &mut Vec<(UiVramSlice, u64)>,
    host_id: HostWindowId,
    keep_gen: Option<u64>,
    retire_fence: u64,
) {
    let start = textures.partition_point(|wt| wt.host_id.0 < host_id.0);
    let mut end = start;
    while end < textures.len() && textures[end].host_id == host_id {
        end += 1;
    }
    if start == end {
        return;
    }
    let mut kept: Option<RetainedWindowTexture> = None;
    for wt in textures.drain(start..end) {
        if keep_gen == Some(wt.backing_gen) {
            kept = Some(wt);
        } else {
            retire_out.push((wt.slice, retire_fence));
        }
    }
    if let Some(wt) = kept {
        textures.insert(start, wt);
    }
}

struct CaptureScratch {
    raw: Vec<u8>,
    packed: Vec<u32>,
}

impl CaptureScratch {
    const fn new() -> Self {
        Self {
            raw: Vec::new(),
            packed: Vec::new(),
        }
    }

    fn take(&mut self) -> (Vec<u8>, Vec<u32>) {
        (
            core::mem::take(&mut self.raw),
            core::mem::take(&mut self.packed),
        )
    }

    fn put(&mut self, mut raw: Vec<u8>, mut packed: Vec<u32>) {
        if raw.capacity() > MAX_SCRATCH_RETAIN_BYTES {
            trim_scratch_if_oversized(&mut raw, MAX_SCRATCH_RETAIN_BYTES);
        }
        if raw.capacity() > self.raw.capacity() {
            self.raw = raw;
        }
        let max_packed = MAX_SCRATCH_RETAIN_BYTES / 4;
        if packed.capacity() > max_packed {
            trim_scratch_if_oversized(&mut packed, max_packed);
        }
        if packed.capacity() > self.packed.capacity() {
            self.packed = packed;
        }
    }

    fn release(&mut self) {
        self.raw = Vec::new();
        self.packed = Vec::new();
    }
}

struct FrameTimingRing {
    samples: [u64; 128],
    cursor: usize,
    count: usize,
    total_us: u64,
    frames: u64,
    last_us: u64,
}

impl FrameTimingRing {
    const fn new() -> Self {
        Self {
            samples: [0; 128],
            cursor: 0,
            count: 0,
            total_us: 0,
            frames: 0,
            last_us: 0,
        }
    }

    fn record(&mut self, us: u64) {
        self.samples[self.cursor] = us;
        self.cursor = (self.cursor + 1) % self.samples.len();
        if self.count < self.samples.len() {
            self.count += 1;
        }
        self.total_us = self.total_us.saturating_add(us);
        self.frames = self.frames.saturating_add(1);
        self.last_us = us;
    }

    fn avg_us(&self) -> u64 {
        self.total_us.checked_div(self.frames).unwrap_or(0)
    }

    fn p99_us(&self) -> u64 {
        p99_u64(&self.samples[..self.count])
    }
}

struct RetiredScene {
    scene: CompositorScene,
    swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    primary_tex: Option<RetainedVramTexture>,
    window_textures: Vec<RetainedWindowTexture>,
}

impl RetiredScene {
    fn can_reclaim(&self) -> bool {
        self.scene.active_capture_lease_count() == 0
            && self.scene.gpu_completed_fence() >= self.scene.last_queued_fence()
    }

    fn retire_all_into_pool(&mut self) {
        let completed = self.scene.gpu_completed_fence();
        let last_q = self.scene.last_queued_fence();
        for (idx, slot) in self.swap_slots.iter_mut().enumerate() {
            if let Some(s) = slot.take() {
                let f = self.scene.slot_last_gpu_fence(idx).unwrap_or(last_q);
                vram_arbiter::retire_persistent_ui(s, f, None);
            }
        }
        if let Some(p) = self.primary_tex.take() {
            vram_arbiter::retire_persistent_ui(p.slice, last_q, None);
        }
        for wt in self.window_textures.drain(..) {
            vram_arbiter::retire_persistent_ui(wt.slice, last_q, None);
        }
        let pins = self.scene.slot_capture_pins();
        vram_arbiter::reclaim_persistent_ui(completed, &pins);
    }
}

struct GpuCompositorState {
    preferred_backend: CompositorBackendKind,
    active_backend: CompositorBackendKind,
    active_scene_gen: u64,
    width: u32,
    height: u32,
    swap_pitch_bytes: u32,
    scene: Option<CompositorScene>,
    swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    primary_tex: Option<RetainedVramTexture>,
    window_textures: Vec<RetainedWindowTexture>,
    retired_scenes: Vec<RetiredScene>,
    needs_full_gop_sync: bool,
    cpu_needs_full_redraw: bool,
    has_pending_retry: bool,
    logged_gpu_active: bool,
    gpu_timing: FrameTimingRing,
    cpu_timing: FrameTimingRing,
    ui_timing: FrameTimingRing,
    uploads: u64,
    zero_upload_frames: u64,
    upload_bytes: u64,
    alloc_failures: u64,
    fallback_frames: u64,
    backdrop_grants: BackdropGrantTable,
    protected_windows: Vec<HostWindowId>,
    backdrop_denied_requests: u64,
    protected_substitutions: u64,
    backdrop_client_reclaims: u64,
    planned_scratch: Vec<PlannedLayer>,
    ordered_ids_scratch: Vec<HostWindowId>,
    stale_ids_scratch: Vec<HostWindowId>,
    prepared_backings_scratch: Vec<PreparedLayerBacking>,
    retire_slices_scratch: Vec<(UiVramSlice, u64)>,
    upload_stage_scratch: Vec<u8>,
}

impl GpuCompositorState {
    const fn new() -> Self {
        Self {
            preferred_backend: CompositorBackendKind::GpuTexturedQuad,
            active_backend: CompositorBackendKind::CpuReference,
            active_scene_gen: 0,
            width: 0,
            height: 0,
            swap_pitch_bytes: 0,
            scene: None,
            swap_slots: [None; SWAPCHAIN_SLOTS],
            primary_tex: None,
            window_textures: Vec::new(),
            retired_scenes: Vec::new(),
            needs_full_gop_sync: true,
            cpu_needs_full_redraw: false,
            has_pending_retry: false,
            logged_gpu_active: false,
            gpu_timing: FrameTimingRing::new(),
            cpu_timing: FrameTimingRing::new(),
            ui_timing: FrameTimingRing::new(),
            uploads: 0,
            zero_upload_frames: 0,
            upload_bytes: 0,
            alloc_failures: 0,
            fallback_frames: 0,
            backdrop_grants: BackdropGrantTable::new(),
            protected_windows: Vec::new(),
            backdrop_denied_requests: 0,
            protected_substitutions: 0,
            backdrop_client_reclaims: 0,
            planned_scratch: Vec::new(),
            ordered_ids_scratch: Vec::new(),
            stale_ids_scratch: Vec::new(),
            prepared_backings_scratch: Vec::new(),
            retire_slices_scratch: Vec::new(),
            upload_stage_scratch: Vec::new(),
        }
    }

    fn drain_retired_scenes(&mut self) {
        let mut i = 0;
        while i < self.retired_scenes.len() {
            if self.retired_scenes[i].can_reclaim() {
                let mut dead = self.retired_scenes.swap_remove(i);
                dead.retire_all_into_pool();
            } else {
                i += 1;
            }
        }
    }

    fn retire_active_scene(&mut self) {
        if let Some(scene) = self.scene.take() {
            let mut retired = RetiredScene {
                scene,
                swap_slots: [
                    self.swap_slots[0].take(),
                    self.swap_slots[1].take(),
                    self.swap_slots[2].take(),
                ],
                primary_tex: self.primary_tex.take(),
                window_textures: core::mem::take(&mut self.window_textures),
            };
            if retired.can_reclaim() {
                retired.retire_all_into_pool();
            } else {
                self.retired_scenes.push(retired);
            }
        }
        self.width = 0;
        self.height = 0;
        self.swap_pitch_bytes = 0;
        self.needs_full_gop_sync = true;
        self.has_pending_retry = false;
        if self.active_backend == CompositorBackendKind::GpuTexturedQuad {
            self.cpu_needs_full_redraw = true;
        }
        self.active_backend = CompositorBackendKind::CpuReference;
        GPU_VISIBLE_SEQ.store(0, Ordering::Release);
        SHADOW_SYNCED_SEQ.store(0, Ordering::Release);
    }

    fn force_detach_all(&mut self) {
        self.retire_active_scene();
        for mut dead in self.retired_scenes.drain(..) {
            dead.retire_all_into_pool();
        }
        self.planned_scratch.clear();
        self.planned_scratch.shrink_to_fit();
        self.ordered_ids_scratch.clear();
        self.ordered_ids_scratch.shrink_to_fit();
        self.stale_ids_scratch.clear();
        self.stale_ids_scratch.shrink_to_fit();
        self.prepared_backings_scratch.clear();
        self.prepared_backings_scratch.shrink_to_fit();
        self.retire_slices_scratch.clear();
        self.retire_slices_scratch.shrink_to_fit();
        self.upload_stage_scratch.clear();
        self.upload_stage_scratch.shrink_to_fit();
        self.active_scene_gen = self.active_scene_gen.wrapping_add(1);
    }

    fn ensure_initialized(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.drain_retired_scenes();
        if self.scene.is_some()
            && self.width == width
            && self.height == height
            && self.swap_slots.iter().all(Option::is_some)
            && self.primary_tex.is_some()
        {
            return Ok(());
        }
        if INJECT_ALLOC_FAIL.swap(false, Ordering::AcqRel) {
            return Err(String::from("injected transactional allocation failure"));
        }
        let fp = TextureFootprint::compute(width, height, 4, false)
            .ok_or_else(|| String::from("invalid desktop swapchain dimensions"))?;
        // Transactional atomic bundle allocation: 3 swapchain slots + 1 primary background texture.
        // If this fails, any previously active scene/mode remains 100% untouched!
        let reqs = [
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
            (fp.pitch_size, 4096),
        ];
        let bundle = vram_arbiter::alloc_persistent_ui_bundle_fixed(&reqs, false, 1)?;
        // Bundle succeeded -> move old scene to deferred retirement (never reclaiming while
        // any CaptureLease or GPU fence is still live!).
        self.retire_active_scene();
        self.active_scene_gen = self.active_scene_gen.wrapping_add(1).max(1);
        self.swap_slots = [Some(bundle[0]), Some(bundle[1]), Some(bundle[2])];
        self.primary_tex = Some(RetainedVramTexture {
            width,
            height,
            pitch_bytes: fp.pitch_bytes as u32,
            slice: bundle[3],
            uploaded_rev: 0,
        });
        self.width = width;
        self.height = height;
        self.swap_pitch_bytes = fp.pitch_bytes as u32;
        let mut scene = CompositorScene::new(width, height);
        for &grant in self.backdrop_grants.grants() {
            scene.grant_backdrop(grant);
        }
        self.scene = Some(scene);
        self.needs_full_gop_sync = true;
        Ok(())
    }
}

static STATE: SpinMutex<GpuCompositorState> = SpinMutex::new(GpuCompositorState::new());
static CAPTURE_SCRATCH: SpinMutex<CaptureScratch> = SpinMutex::new(CaptureScratch::new());
static GPU_VISIBLE_SEQ: AtomicU64 = AtomicU64::new(0);
static SHADOW_SYNCED_SEQ: AtomicU64 = AtomicU64::new(0);
static CAPTURE_READS: AtomicU64 = AtomicU64::new(0);
static CAPTURE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CAPTURE_IN_FLIGHT: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
static INJECT_ALLOC_FAIL: AtomicBool = AtomicBool::new(false);
static GPU_ACTIVE_HINT: AtomicBool = AtomicBool::new(false);
static PENDING_RETRY_HINT: AtomicBool = AtomicBool::new(false);
static PREFERS_GPU_HINT: AtomicBool = AtomicBool::new(true);
static CPU_FULL_REDRAW_HINT: AtomicBool = AtomicBool::new(false);

#[inline]
fn sync_state_hints(st: &GpuCompositorState) {
    GPU_ACTIVE_HINT.store(
        st.active_backend == CompositorBackendKind::GpuTexturedQuad,
        Ordering::Release,
    );
    PENDING_RETRY_HINT.store(st.has_pending_retry, Ordering::Release);
    PREFERS_GPU_HINT.store(
        st.preferred_backend == CompositorBackendKind::GpuTexturedQuad,
        Ordering::Release,
    );
    CPU_FULL_REDRAW_HINT.store(st.cpu_needs_full_redraw, Ordering::Release);
}

struct StateGuard<'a>(SpinMutexGuard<'a, GpuCompositorState>);

impl core::ops::Deref for StateGuard<'_> {
    type Target = GpuCompositorState;

    #[inline]
    fn deref(&self) -> &GpuCompositorState {
        &self.0
    }
}

impl core::ops::DerefMut for StateGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut GpuCompositorState {
        &mut self.0
    }
}

impl Drop for StateGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        sync_state_hints(&self.0);
    }
}

#[inline]
fn lock_state() -> StateGuard<'static> {
    StateGuard(STATE.lock())
}

/// Tears down GPU compositor VRAM allocations cleanly on GPU detach/unload, waiting briefly
/// for any in-flight capture DMA readback to finish before GSP/VRAM teardown.
pub fn on_gpu_detach() {
    let deadline = cpu::now_nanos().saturating_add(500_000_000);
    while CAPTURE_IN_FLIGHT.load(Ordering::Acquire) > 0 && cpu::now_nanos() < deadline {
        core::hint::spin_loop();
    }
    {
        let mut st = lock_state();
        st.force_detach_all();
        st.logged_gpu_active = false;
    }
    CAPTURE_SCRATCH.lock().release();
}

/// Returns `true` when the GPU compositor is actively presenting the daily desktop.
#[inline]
pub fn is_gpu_active() -> bool {
    GPU_ACTIVE_HINT.load(Ordering::Acquire)
}

/// Returns `true` if a previous GPU frame deferred (`skipped_busy`) or was blocked by capture
/// back-pressure and needs an immediate retry.
#[inline]
pub fn has_pending_retry() -> bool {
    PENDING_RETRY_HINT.load(Ordering::Acquire)
}

/// Returns `true` if the user/policy currently prefers the GPU textured-quad backend.
#[inline]
pub fn prefers_gpu() -> bool {
    PREFERS_GPU_HINT.load(Ordering::Acquire)
}

/// Returns `true` if a pending CPU takeover full-screen redraw has not yet run.
#[inline]
pub fn needs_cpu_full_redraw() -> bool {
    CPU_FULL_REDRAW_HINT.load(Ordering::Acquire)
}

/// Returns `true` once when the CPU reference path takes over after GPU frames (so the CPU
/// path paints a full-screen frame into `fb.shadow` instead of leaving stale corners).
pub fn take_cpu_full_redraw_needed() -> bool {
    if !CPU_FULL_REDRAW_HINT.load(Ordering::Acquire) {
        return false;
    }
    let mut st = lock_state();
    let needed = st.cpu_needs_full_redraw;
    st.cpu_needs_full_redraw = false;
    needed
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

static UI_COMPOSITIONS: AtomicU64 = AtomicU64::new(0);

pub fn count_ui_composition() {
    UI_COMPOSITIONS.fetch_add(1, Ordering::Relaxed);
}

static CPU_REDRAWN_PX: AtomicU64 = AtomicU64::new(0);
static GPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
static WGPU_GPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
static WGPU_CPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
static WGPU_LAYERS_COMPOSITED: AtomicU64 = AtomicU64::new(0);
static WGPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
static WGPU_ZERO_DAMAGE_SKIPS: AtomicU64 = AtomicU64::new(0);

pub fn count_cpu_redrawn_px(pixels: u64) {
    CPU_REDRAWN_PX.fetch_add(pixels, Ordering::Relaxed);
}

/// Records one `CranposeWgpuHost` compositing pass (GPU vs CPU fallback) and its damaged area.
#[cfg_attr(not(feature = "wgpu-custom"), allow(dead_code))]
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
pub fn record_wgpu_zero_damage_skip() {
    WGPU_ZERO_DAMAGE_SKIPS.fetch_add(1, Ordering::Relaxed);
}

/// Selects the preferred compositor backend (`cpu_reference` or `gpu_textured_quad`).
pub fn set_preferred_backend(kind: CompositorBackendKind) {
    let mut st = lock_state();
    st.preferred_backend = kind;
    if kind == CompositorBackendKind::CpuReference {
        if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
            st.cpu_needs_full_redraw = true;
        }
        st.active_backend = CompositorBackendKind::CpuReference;
        st.has_pending_retry = false;
        st.needs_full_gop_sync = true;
    } else {
        st.needs_full_gop_sync = true;
        st.has_pending_retry = true;
    }
}

/// Arms a one-shot transactional allocation failure for live recovery verification.
pub fn inject_next_alloc_failure() {
    INJECT_ALLOC_FAIL.store(true, Ordering::Release);
}

/// Grants a client application bounded scoped-backdrop sampling capability.
#[allow(dead_code)]
pub fn grant_backdrop_capability(grant: BackdropGrant) {
    let mut st = STATE.lock();
    st.backdrop_grants.grant(grant);
    if let Some(ref mut scene) = st.scene {
        scene.grant_backdrop(grant);
    }
}

/// Revokes a client's backdrop capability and reclaims all of its scratch VRAM bytes.
#[allow(dead_code)]
pub fn revoke_backdrop_capability(client_id: BackdropClientId) -> u64 {
    let mut st = STATE.lock();
    let _ = st.backdrop_grants.revoke(client_id);
    if let Some(ref mut scene) = st.scene {
        let freed = scene.revoke_backdrop(client_id);
        if freed > 0 {
            st.backdrop_client_reclaims += 1;
        }
        freed
    } else {
        0
    }
}

/// Handles client termination by unmapping its windows, revoking its grant, and reclaiming
/// 100% of its scoped-backdrop scratch reservation.
#[allow(dead_code)]
pub fn reclaim_dead_backdrop_client(client_id: BackdropClientId) -> u64 {
    let mut st = STATE.lock();
    let _ = st.backdrop_grants.revoke(client_id);
    if let Some(ref mut scene) = st.scene {
        let freed = scene.on_client_died(client_id);
        if freed > 0 {
            st.backdrop_client_reclaims += 1;
        }
        freed
    } else {
        0
    }
}

/// Marks or clears protected-content isolation on a window so backdrop samplers redact it.
#[allow(dead_code)]
pub fn set_window_protected(host_id: HostWindowId, protected: bool) {
    let mut st = STATE.lock();
    if protected {
        if !st.protected_windows.contains(&host_id) {
            st.protected_windows.push(host_id);
        }
    } else {
        st.protected_windows.retain(|&id| id != host_id);
    }
    if let Some(ref mut scene) = st.scene {
        let _ = scene.set_window_protected(host_id, protected);
    }
}

/// Validates and attaches an effect-agnostic scoped backdrop descriptor to `host_id` fail-closed.
#[allow(dead_code)]
pub fn configure_window_backdrop(
    host_id: HostWindowId,
    spec: BackdropEffectSpec,
) -> Result<ValidatedBackdropEffect, BackdropRejectReason> {
    let mut st = STATE.lock();
    let Some(ref mut scene) = st.scene else {
        st.backdrop_denied_requests += 1;
        return Err(BackdropRejectReason::UnknownWindow);
    };
    let res = scene.set_window_backdrop_effect(host_id, spec);
    if res.is_err() {
        st.backdrop_denied_requests += 1;
    }
    res
}

fn abort_to_cpu_fallback(st: &mut GpuCompositorState, sub: FrameSubmission) -> GpuComposeOutcome {
    if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
        vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
    }
    if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
        st.cpu_needs_full_redraw = true;
    }
    st.fallback_frames += 1;
    GpuComposeOutcome::UseCpuFallback
}

// Uploads tightly packed RGBA8/BGRA8 rows into a Turing 256-byte-pitched VRAM texture,
// reusing `stage_scratch` when row pitch padding is required so steady-state uploads allocate
// zero kernel heap buffers and cap retained staging capacity.
fn upload_rgba_pitched(
    dst_va: u64,
    pitch_bytes: u32,
    width: u32,
    height: u32,
    rgba: &[u8],
    stage_scratch: &mut Vec<u8>,
) -> Result<u64, String> {
    let staged = stage_rgba_pitched_into(rgba, width, height, pitch_bytes, stage_scratch)
        .map_err(String::from)?;
    let upload_len = staged.len() as u64;
    let res = nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(dst_va, staged));
    if stage_scratch.capacity() > MAX_SCRATCH_RETAIN_BYTES {
        trim_scratch_if_oversized(stage_scratch, MAX_SCRATCH_RETAIN_BYTES);
    }
    res?;
    Ok(upload_len)
}

/// Executes one incremental daily-desktop frame on the RTX 2070 GPU compositor.
#[allow(clippy::too_many_arguments)]
pub fn compose_and_present(
    width: u32,
    height: u32,
    primary_rgba: &[u8],
    primary_content_rev: u64,
    layers: &[DesktopLayerInput<'_>],
    focused_host_id: Option<HostWindowId>,
    force_full: bool,
    pace_vsync: bool,
) -> GpuComposeOutcome {
    if width == 0 || height == 0 || !nvgpu_ui::is_ready() {
        return GpuComposeOutcome::UseCpuFallback;
    }
    let t0 = cpu::now_nanos();
    let mut guard = lock_state();
    let st = &mut *guard;
    if st.preferred_backend == CompositorBackendKind::CpuReference {
        return GpuComposeOutcome::UseCpuFallback;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
            st.cpu_needs_full_redraw = true;
        }
        st.fallback_frames += 1;
        return GpuComposeOutcome::UseCpuFallback;
    }
    if let Err(e) = st.ensure_initialized(width, height) {
        if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
            st.cpu_needs_full_redraw = true;
        }
        st.alloc_failures += 1;
        st.fallback_frames += 1;
        kprintln!(
            "[gpu-compositor] alloc failed (keeping fallback intact): {}",
            e
        );
        return GpuComposeOutcome::UseCpuFallback;
    }

    // 1a. Transactional VRAM pre-allocation & upload for any newly mapped or resized window
    // BEFORE mutating `CompositorScene` or retiring any existing backing! If allocation or
    // upload fails (including forced alloc failure on resize), the previous backing and scene
    // stay 100% intact and the following repaint retries cleanly.
    st.prepared_backings_scratch.clear();
    let mut next_gen_hint = st.scene.as_ref().unwrap().next_backing_gen();
    for layer in layers {
        let needs_new_slice = match st.scene.as_ref().unwrap().window(layer.host_id) {
            None => true,
            Some(ex) => {
                ex.surface_w != layer.width
                    || ex.surface_h != layer.height
                    || find_window_tex_idx(&st.window_textures, layer.host_id, ex.backing_gen)
                        .is_none()
            }
        };
        if !needs_new_slice {
            continue;
        }
        if INJECT_ALLOC_FAIL.swap(false, Ordering::AcqRel) {
            for p in st.prepared_backings_scratch.drain(..) {
                vram_arbiter::free_persistent_ui_slice(p.slice);
            }
            if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
                st.cpu_needs_full_redraw = true;
            }
            st.alloc_failures += 1;
            st.fallback_frames += 1;
            return GpuComposeOutcome::UseCpuFallback;
        }
        let Some(fp) = TextureFootprint::compute(layer.width, layer.height, 4, false) else {
            continue;
        };
        let slice = match vram_arbiter::alloc_persistent_ui(
            fp.pitch_size,
            4096,
            0,
            false,
            next_gen_hint,
        ) {
            Ok(s) => s,
            Err(e) => {
                for p in st.prepared_backings_scratch.drain(..) {
                    vram_arbiter::free_persistent_ui_slice(p.slice);
                }
                if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
                    st.cpu_needs_full_redraw = true;
                }
                st.alloc_failures += 1;
                st.fallback_frames += 1;
                kprintln!(
                    "[gpu-compositor] transactional window tex alloc failed (old backing intact): {}",
                    e
                );
                return GpuComposeOutcome::UseCpuFallback;
            }
        };
        next_gen_hint = next_gen_hint.wrapping_add(1);
        match upload_rgba_pitched(
            slice.gpu_va,
            fp.pitch_bytes as u32,
            layer.width,
            layer.height,
            layer.rgba,
            &mut st.upload_stage_scratch,
        ) {
            Ok(bytes) => {
                st.prepared_backings_scratch.push(PreparedLayerBacking {
                    host_id: layer.host_id,
                    width: layer.width,
                    height: layer.height,
                    pitch_bytes: fp.pitch_bytes as u32,
                    slice,
                    content_rev: layer.content_rev,
                    uploaded_bytes: bytes,
                });
            }
            Err(_) => {
                vram_arbiter::free_persistent_ui_slice(slice);
                for p in st.prepared_backings_scratch.drain(..) {
                    vram_arbiter::free_persistent_ui_slice(p.slice);
                }
                if st.active_backend == CompositorBackendKind::GpuTexturedQuad {
                    st.cpu_needs_full_redraw = true;
                }
                st.fallback_frames += 1;
                return GpuComposeOutcome::UseCpuFallback;
            }
        }
    }

    // 1b. Commit authoritative window list, geometry, and content revisions into CompositorScene.
    let mut frame_uploads = 0u64;
    st.retire_slices_scratch.clear();
    st.ordered_ids_scratch.clear();
    st.ordered_ids_scratch
        .extend(layers.iter().map(|l| l.host_id));
    {
        let scene = st.scene.as_mut().unwrap();
        // Unmap windows no longer present.
        st.stale_ids_scratch.clear();
        for w in scene.windows() {
            if !st.ordered_ids_scratch.contains(&w.id) {
                st.stale_ids_scratch.push(w.id);
            }
        }
        for &sid in &st.stale_ids_scratch {
            let rf = scene.active_retire_fence();
            scene.unmap_window(sid);
            retire_window_tex_for(
                &mut st.window_textures,
                &mut st.retire_slices_scratch,
                sid,
                None,
                rf,
            );
        }

        // Map, show/hide, move, resize, or mark content dirty for every live router window.
        for layer in layers {
            if let Some((mut cur_gen, ex_w, ex_h)) = scene
                .window(layer.host_id)
                .map(|e| (e.backing_gen, e.surface_w, e.surface_h))
            {
                let _ = scene.set_visible(layer.host_id, layer.visible);
                let _ = scene.set_opacity(layer.host_id, layer.opacity);
                if ex_w != layer.width || ex_h != layer.height {
                    let rf = scene.active_retire_fence();
                    if let Some(new_gen) =
                        scene.resize_window(layer.host_id, layer.width, layer.height)
                    {
                        cur_gen = new_gen;
                        retire_window_tex_for(
                            &mut st.window_textures,
                            &mut st.retire_slices_scratch,
                            layer.host_id,
                            Some(new_gen),
                            rf,
                        );
                        if let Some(pos) = st
                            .prepared_backings_scratch
                            .iter()
                            .position(|p| p.host_id == layer.host_id)
                        {
                            let prep = st.prepared_backings_scratch.swap_remove(pos);
                            let rev = scene.window(layer.host_id).map_or(1, |w| w.content_rev);
                            let _ = scene.mark_layer_uploaded(layer.host_id, new_gen, rev);
                            frame_uploads += 1;
                            st.uploads += 1;
                            st.upload_bytes = st.upload_bytes.saturating_add(prep.uploaded_bytes);
                            insert_window_tex_sorted(
                                &mut st.window_textures,
                                RetainedWindowTexture {
                                    host_id: layer.host_id,
                                    backing_gen: new_gen,
                                    width: prep.width,
                                    height: prep.height,
                                    pitch_bytes: prep.pitch_bytes,
                                    slice: prep.slice,
                                    last_seen_content_rev: prep.content_rev,
                                },
                            );
                        }
                    }
                } else if let Some(pos) = st
                    .prepared_backings_scratch
                    .iter()
                    .position(|p| p.host_id == layer.host_id)
                {
                    let prep = st.prepared_backings_scratch.swap_remove(pos);
                    let rev = scene.window(layer.host_id).map_or(1, |w| w.content_rev);
                    let _ = scene.mark_layer_uploaded(layer.host_id, cur_gen, rev);
                    frame_uploads += 1;
                    st.uploads += 1;
                    st.upload_bytes = st.upload_bytes.saturating_add(prep.uploaded_bytes);
                    insert_window_tex_sorted(
                        &mut st.window_textures,
                        RetainedWindowTexture {
                            host_id: layer.host_id,
                            backing_gen: cur_gen,
                            width: prep.width,
                            height: prep.height,
                            pitch_bytes: prep.pitch_bytes,
                            slice: prep.slice,
                            last_seen_content_rev: prep.content_rev,
                        },
                    );
                }
                let _ = scene.move_window(layer.host_id, layer.dst_x, layer.dst_y);
                let seen_rev = find_window_tex_idx(&st.window_textures, layer.host_id, cur_gen)
                    .map_or(0, |idx| st.window_textures[idx].last_seen_content_rev);
                if seen_rev != layer.content_rev {
                    let _ = scene.mark_content_dirty(layer.host_id, cur_gen, None);
                }
            } else {
                let _ = scene.map_window(WindowMapSpec {
                    id: layer.host_id,
                    run_id: RunId(layer.host_id.0),
                    menu_owner: None,
                    provider: WindowProvider::Native {
                        node_id: layer.node_id,
                    },
                    title: String::new(),
                    dst_x: layer.dst_x,
                    dst_y: layer.dst_y,
                    width: layer.width,
                    height: layer.height,
                    translucent: layer.translucent,
                    opacity: layer.opacity,
                    backdrop_blur_radius: layer.backdrop_blur_radius,
                });
                if let Some(pos) = st
                    .prepared_backings_scratch
                    .iter()
                    .position(|p| p.host_id == layer.host_id)
                    && let Some(mapped) = scene
                        .window(layer.host_id)
                        .map(|w| (w.backing_gen, w.content_rev))
                {
                    let prep = st.prepared_backings_scratch.swap_remove(pos);
                    let _ = scene.mark_layer_uploaded(layer.host_id, mapped.0, mapped.1);
                    frame_uploads += 1;
                    st.uploads += 1;
                    st.upload_bytes = st.upload_bytes.saturating_add(prep.uploaded_bytes);
                    insert_window_tex_sorted(
                        &mut st.window_textures,
                        RetainedWindowTexture {
                            host_id: layer.host_id,
                            backing_gen: mapped.0,
                            width: prep.width,
                            height: prep.height,
                            pitch_bytes: prep.pitch_bytes,
                            slice: prep.slice,
                            last_seen_content_rev: prep.content_rev,
                        },
                    );
                }
                if !layer.visible {
                    let _ = scene.set_visible(layer.host_id, false);
                }
            }
        }
        scene.sync_z_order(&st.ordered_ids_scratch, focused_host_id);
        for &pid in &st.protected_windows {
            let _ = scene.set_window_protected(pid, true);
        }
        if force_full || st.needs_full_gop_sync {
            scene.mark_background_dirty(PixelRect::new(0, 0, width, height));
        }
        if st
            .primary_tex
            .as_ref()
            .is_some_and(|p| p.uploaded_rev != primary_content_rev)
        {
            scene.mark_background_dirty(PixelRect::new(0, 0, width, height));
        }
    }
    for p in st.prepared_backings_scratch.drain(..) {
        vram_arbiter::free_persistent_ui_slice(p.slice);
    }
    for (slice, rf) in st.retire_slices_scratch.drain(..) {
        vram_arbiter::retire_persistent_ui(slice, rf, None);
    }

    // 2. Plan frame via shared CompositorScene into reusable scratch (zero steady-state allocs).
    // Distinguish back-pressure (unpresented damage waiting for capture-pinned or busy slots)
    // from genuinely idle so pending updates always present once a capture drops!
    let Some(mut sub) = st
        .scene
        .as_mut()
        .unwrap()
        .begin_frame_into(&mut st.planned_scratch)
    else {
        if st.scene.as_ref().unwrap().has_unpresented_damage() {
            st.has_pending_retry = true;
            return GpuComposeOutcome::Presented { skipped_busy: true };
        }
        st.has_pending_retry = false;
        return GpuComposeOutcome::Idle;
    };

    // 2b. If a partial frosted frame expands `read_bounds` beyond `sub.damage` AND two aligned
    // work areas cannot fit inside transient `gop_scratch`, replan as full-screen damage with
    // all visible layers so `back_va` never suffers clamped border blur outside `sub.damage`.
    let scratch_region = nvgpu_ui::gop_scratch_region();
    let initial_plan =
        gpu_comp_plan_work_scratch(sub.read_bounds, sub.damage, 0, 0, scratch_region);
    if sub.read_bounds != sub.damage
        && !initial_plan.fits_work_scratch
        && let Some((full_sub, full_planned)) = st.scene.as_mut().unwrap().replan_full_screen(sub)
    {
        sub = full_sub;
        st.planned_scratch = full_planned;
    }

    // 3. Upload ONLY changed textures (primary if dirty + existing layers with `needs_upload`).
    if let Some(ref mut ptex) = st.primary_tex
        && ptex.uploaded_rev != primary_content_rev
    {
        match upload_rgba_pitched(
            ptex.slice.gpu_va,
            ptex.pitch_bytes,
            ptex.width,
            ptex.height,
            primary_rgba,
            &mut st.upload_stage_scratch,
        ) {
            Ok(bytes) => {
                ptex.uploaded_rev = primary_content_rev;
                frame_uploads += 1;
                st.uploads += 1;
                st.upload_bytes = st.upload_bytes.saturating_add(bytes);
            }
            Err(_) => return abort_to_cpu_fallback(st, sub),
        }
    }

    for i in 0..st.planned_scratch.len() {
        let pl = st.planned_scratch[i];
        if !pl.needs_upload {
            continue;
        }
        let Some(input) = layers.iter().find(|l| l.host_id == pl.window_id) else {
            continue;
        };
        if let Some(wt_idx) = find_window_tex_idx(&st.window_textures, pl.window_id, pl.backing_gen)
        {
            let wt = &mut st.window_textures[wt_idx];
            match upload_rgba_pitched(
                wt.slice.gpu_va,
                wt.pitch_bytes,
                wt.width,
                wt.height,
                input.rgba,
                &mut st.upload_stage_scratch,
            ) {
                Ok(bytes) => {
                    wt.last_seen_content_rev = input.content_rev;
                    frame_uploads += 1;
                    st.uploads += 1;
                    st.upload_bytes = st.upload_bytes.saturating_add(bytes);
                    st.scene.as_mut().unwrap().mark_layer_uploaded(
                        pl.window_id,
                        pl.backing_gen,
                        pl.content_rev,
                    );
                }
                Err(_) => return abort_to_cpu_fallback(st, sub),
            }
        }
    }
    if frame_uploads == 0 {
        st.zero_upload_frames += 1;
    }

    // 4. Composite in GDDR6 VRAM onto `swap_slots[sub.back_slot]` (ZERO PCIe readbacks!).
    // When backdrop frost expands `read_bounds` beyond `sub.damage` and fits alongside the H-pass
    // buffer inside `gop_scratch`, evaluate into `work_va` at the top of `gop_scratch` and copy
    // strictly `sub.damage` into `back_va` so pixels outside `sub.damage` never suffer border clamping.
    let back_va = st.swap_slots[sub.back_slot].unwrap().gpu_va;
    let back_pitch_bytes = st.swap_pitch_bytes;
    let back_pitch_px = back_pitch_bytes / 4;
    let primary_va = st.primary_tex.as_ref().unwrap().slice.gpu_va;
    let primary_pitch_px = st.primary_tex.as_ref().unwrap().pitch_bytes / 4;
    let is_bgrx = nvgpu_ui::gop_geometry().is_some_and(|(_, _, _, bgrx)| bgrx);
    let rb = sub.read_bounds;
    let plan = gpu_comp_plan_work_scratch(rb, sub.damage, back_va, back_pitch_px, scratch_region);
    let use_work_scratch = plan.use_work_scratch;
    let target_va = plan.target_va;
    let target_pitch_px = plan.target_pitch_px;
    let ox = plan.offset_x;
    let oy = plan.offset_y;
    let b_x0 = plan.bounds_x0;
    let b_y0 = plan.bounds_y0;
    let b_x1 = plan.bounds_x1;
    let b_y1 = plan.bounds_y1;

    if nvgpu_ui::composite_vram_rect(
        target_va,
        target_pitch_px,
        primary_va,
        primary_pitch_px,
        b_x0,
        b_y0,
        rb.x,
        rb.y,
        rb.width,
        rb.height,
        false,
        is_bgrx,
        false,
        255,
    )
    .is_err()
    {
        return abort_to_cpu_fallback(st, sub);
    }

    for i in 0..st.planned_scratch.len() {
        let pl = st.planned_scratch[i];
        let Some(wt_idx) = find_window_tex_idx(&st.window_textures, pl.window_id, pl.backing_gen)
        else {
            continue;
        };
        let wt = &st.window_textures[wt_idx];
        let Some(blit) =
            gpu_comp_clip_layer_blit(pl.dst_x, pl.dst_y, pl.src_crop, width, height, rb, ox, oy)
        else {
            continue;
        };
        let tex_pitch_px = wt.pitch_bytes / 4;
        if pl.has_backdrop_effect && pl.substitutes_protected {
            // Never let the raw in-place GPU frost shader read live protected VRAM pixels;
            // fail closed to the sanitized reference path that enforces protected substitution.
            st.protected_substitutions += 1;
            return abort_to_cpu_fallback(st, sub);
        }
        let clamped_radius = gpu_comp_clamp_backdrop_radius(
            pl.backdrop_margin_px,
            pl.backdrop_blur_radius,
            MAX_CUMULATIVE_MARGIN_PX,
        );
        if clamped_radius > 0
            && nvgpu_ui::frost_vram_rect(
                target_va,
                target_pitch_px,
                wt.slice.gpu_va,
                tex_pitch_px,
                blit.target_x,
                blit.target_y,
                blit.src_x,
                blit.src_y,
                blit.width,
                blit.height,
                b_x0,
                b_y0,
                b_x1,
                b_y1,
                clamped_radius,
                pl.opacity,
            )
            .is_err()
        {
            return abort_to_cpu_fallback(st, sub);
        }
        // Cranpose `PixelsRenderer` outputs straight (unpremultiplied) RGBA matching
        // `fb/blend.rs::blend_rgba_px`, so set `straight_alpha = true` for crisp anti-aliased
        // rounded corners and exact brightness parity with the CPU reference path!
        if nvgpu_ui::composite_vram_rect(
            target_va,
            target_pitch_px,
            wt.slice.gpu_va,
            tex_pitch_px,
            blit.target_x,
            blit.target_y,
            blit.src_x,
            blit.src_y,
            blit.width,
            blit.height,
            pl.translucent,
            is_bgrx,
            true,
            pl.opacity,
        )
        .is_err()
        {
            return abort_to_cpu_fallback(st, sub);
        }
    }

    if use_work_scratch {
        let dmg = sub.damage;
        let copy_res = nvgpu_ui::composite_vram_rect(
            back_va,
            back_pitch_px,
            target_va,
            target_pitch_px,
            dmg.x,
            dmg.y,
            dmg.x - rb.x,
            dmg.y - rb.y,
            dmg.width,
            dmg.height,
            false,
            false,
            false,
            255,
        );
        if copy_res.is_err() {
            return abort_to_cpu_fallback(st, sub);
        }
    }

    // 5. Mark queued + signal completed Turing compute fence + reclaim retired VRAM spans.
    let scene = st.scene.as_mut().unwrap();
    let _ = scene.mark_queued(sub);
    let _ = scene.on_gpu_fence_complete(sub.gpu_fence);
    let pins = scene.slot_capture_pins();
    vram_arbiter::reclaim_persistent_ui(scene.gpu_completed_fence(), &pins);

    // 6. Present damaged rect (or full screen on initial GPU takeover) from VRAM -> UEFI GOP.
    let pres_rect = if st.needs_full_gop_sync || force_full {
        PixelRect::new(0, 0, width, height)
    } else {
        sub.damage
    };
    let present_res = nvgpu_ui::present_vram_subrect(
        back_va,
        back_pitch_bytes,
        pres_rect.x,
        pres_rect.y,
        pres_rect.x,
        pres_rect.y,
        pres_rect.width,
        pres_rect.height,
        pace_vsync,
    );
    let (present_ok, skipped_busy) = match present_res {
        Ok(ps) => (!ps.skipped_busy, ps.skipped_busy),
        Err(_) => (false, true),
    };
    let committed = st.scene.as_mut().unwrap().commit_present(sub, present_ok);
    let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1000;
    if committed {
        st.needs_full_gop_sync = false;
        st.cpu_needs_full_redraw = true;
        st.has_pending_retry = st.scene.as_ref().unwrap().has_unpresented_damage();
        st.active_backend = CompositorBackendKind::GpuTexturedQuad;
        st.gpu_timing.record(elapsed_us);
        GPU_DAMAGED_PX.fetch_add(sub.damage.area_px(), Ordering::Relaxed);
        let vseq = st.scene.as_ref().unwrap().visible_seq();
        GPU_VISIBLE_SEQ.store(vseq, Ordering::Release);
        st.drain_retired_scenes();
        if !st.logged_gpu_active {
            st.logged_gpu_active = true;
            kprintln!(
                "[gpu-compositor] backend=gpu_textured_quad active {}x{} swap=3 slots first_frame={}us",
                width,
                height,
                elapsed_us
            );
        }
        drop(guard);
        fb::mark_live_content_completed();
        GpuComposeOutcome::Presented {
            skipped_busy: false,
        }
    } else {
        st.has_pending_retry = true;
        GpuComposeOutcome::Presented { skipped_busy }
    }
}

/// Synchronizes the live completed GPU front swapchain slot into `fb::Framebuffer::shadow`
/// **strictly on demand** for capture consumers (`/screen.bmp`, VNC, Cranshot, CranVR).
///
/// Returns `true` when `fb.shadow` holds a synchronized CPU-readable frame (including when the
/// CPU backend is active or when the cache already matches `visible_seq`), or `false` if GPU
/// readback could not run right now (caller should keep VNC/CranVR requests pending!).
///
/// Acquires an opaque single-use [`CaptureLease`] pinning the owning scene's front slot
/// immutable across concurrent flips and mode switches, validates `(scene_gen, visible_seq)`
/// before publishing bytes into `fb.shadow`, and routes lease release back to the exact owning
/// scene (even if moved into `retired_scenes` during a concurrent mode switch).
pub fn sync_front_to_shadow_if_needed() -> bool {
    let cur_seq = GPU_VISIBLE_SEQ.load(Ordering::Acquire);
    if cur_seq == 0 {
        return true;
    }
    if SHADOW_SYNCED_SEQ.load(Ordering::Acquire) == cur_seq {
        CAPTURE_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if !nvgpu_ui::is_ready() || !vram_arbiter::can_submit_ui_gpu() {
        return false;
    }

    CAPTURE_IN_FLIGHT.fetch_add(1, Ordering::AcqRel);
    // Acquire opaque CaptureLease under short lock, then run PCIe readback OUTSIDE the lock
    // while `lease` pins `slot` immutable!
    let acquired = {
        let mut guard = lock_state();
        let st = &mut *guard;
        if st.active_backend != CompositorBackendKind::GpuTexturedQuad {
            None
        } else if let Some(ref mut scene) = st.scene {
            if scene.visible_seq() == 0 {
                None
            } else {
                let lease = scene.acquire_capture_lease();
                if let Some(slot_slice) = st.swap_slots[lease.slot()] {
                    Some((
                        st.active_scene_gen,
                        lease,
                        slot_slice.gpu_va,
                        st.swap_pitch_bytes,
                        st.width,
                        st.height,
                    ))
                } else {
                    let _ = scene.release_capture_lease(lease);
                    None
                }
            }
        } else {
            None
        }
    };
    let Some((scene_gen, lease, slot_va, pitch_bytes, width, height)) = acquired else {
        CAPTURE_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
        // If CPU backend took over concurrently, shadow is already valid!
        return GPU_VISIBLE_SEQ.load(Ordering::Acquire) == 0
            || SHADOW_SYNCED_SEQ.load(Ordering::Acquire)
                == GPU_VISIBLE_SEQ.load(Ordering::Acquire);
    };

    let pitch = pitch_bytes as usize;
    let w = width as usize;
    let h = height as usize;
    let (mut raw, mut packed_buf) = CAPTURE_SCRATCH.lock().take();
    let raw_len = pitch.saturating_mul(h);
    if raw.len() != raw_len {
        raw.resize(raw_len, 0);
    }
    let dl_ok =
        nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(slot_va, &mut raw)).is_ok();
    let packed_ok = dl_ok && pack_pitched_bgra_to_u32(&raw, pitch, w, h, &mut packed_buf).is_ok();

    let lease_seq = lease.visible_seq();
    let up_to_date = {
        let mut guard = lock_state();
        let st = &mut *guard;
        let mut published = false;
        // Validate scene generation & sequence BEFORE publishing into `fb.shadow` so a stale
        // read from a superseded scene or CPU takeover can NEVER overwrite newer shadow bytes!
        if packed_ok
            && st.active_scene_gen == scene_gen
            && st.active_backend == CompositorBackendKind::GpuTexturedQuad
            && SHADOW_SYNCED_SEQ.load(Ordering::Acquire) < lease_seq
        {
            fb::write_shadow_pixels_no_seq(&packed_buf);
            SHADOW_SYNCED_SEQ.store(lease_seq, Ordering::Release);
            CAPTURE_READS.fetch_add(1, Ordering::Relaxed);
            published = true;
        }
        // Route lease release back to its exact owning scene (active OR retired during readback!).
        let mut remaining = Some(lease);
        if let Some(ref mut scene) = st.scene
            && let Some(l) = remaining.take()
        {
            match scene.release_capture_lease(l) {
                Ok(()) => {
                    let pins = scene.slot_capture_pins();
                    vram_arbiter::reclaim_persistent_ui(scene.gpu_completed_fence(), &pins);
                    if scene.has_unpresented_damage() {
                        st.has_pending_retry = true;
                    }
                }
                Err(returned) => remaining = Some(returned),
            }
        }
        if let Some(mut l) = remaining {
            for r in &mut st.retired_scenes {
                match r.scene.release_capture_lease(l) {
                    Ok(()) => {
                        break;
                    }
                    Err(returned) => l = returned,
                }
            }
        }
        st.drain_retired_scenes();
        published
            || (st.active_scene_gen == scene_gen
                && st.active_backend == CompositorBackendKind::GpuTexturedQuad
                && SHADOW_SYNCED_SEQ.load(Ordering::Acquire) >= lease_seq)
    };
    CAPTURE_SCRATCH.lock().put(raw, packed_buf);
    CAPTURE_IN_FLIGHT.fetch_sub(1, Ordering::AcqRel);
    up_to_date
}

/// Live JSON telemetry for `GET /gpu/compositor` and `GET /gpu/compositor/status`
/// (backend, sequence, timings, damaged pixel area, wgpu composite counts, VRAM pool, pins).
pub fn status_json() -> String {
    let st = STATE.lock();
    let (
        vseq,
        fence,
        front_slot,
        skipped,
        aborted,
        pins,
        win_count,
        retired_backings,
        backdrop_scratch_bytes,
        backdrop_scratch_cap_bytes,
        scene_protected_subs,
        scene_denied_reqs,
        scene_client_reclaims,
    ) = st.scene.as_ref().map_or(
        (
            0,
            0,
            0,
            0,
            0,
            [0, 0, 0],
            0,
            0,
            0,
            DEFAULT_GLOBAL_SCRATCH_CAP_BYTES,
            0,
            0,
            0,
        ),
        |sc| {
            let bs = sc.backdrop_scratch_stats();
            (
                sc.visible_seq(),
                sc.gpu_completed_fence(),
                sc.front_slot(),
                sc.skipped_presents(),
                sc.aborted_frames(),
                sc.slot_capture_pins(),
                sc.windows().len(),
                sc.retired_backings().len(),
                bs.used_bytes,
                bs.global_cap_bytes,
                sc.protected_substitutions(),
                sc.backdrop_denied_requests(),
                bs.client_death_reclaims,
            )
        },
    );
    let backdrop_grants = st.backdrop_grants.active_grant_count();
    let backdrop_protected_substitutions = st
        .protected_substitutions
        .saturating_add(scene_protected_subs);
    let backdrop_denied_requests = st.backdrop_denied_requests.max(scene_denied_reqs);
    let backdrop_client_reclaims = st.backdrop_client_reclaims.max(scene_client_reclaims);
    let (ui_cap, ui_live, ui_retire, ui_free, ui_frags) = vram_arbiter::persistent_pool_stats();
    let mut out = String::with_capacity(1536);
    write_gpu_compositor_status_json_into(
        &mut out,
        &GpuCompositorStatusSnapshot {
            backend: st.active_backend.as_str(),
            preferred_backend: st.preferred_backend.as_str(),
            gpu_attached: nvgpu_ui::is_ready(),
            width: st.width,
            height: st.height,
            swap_slots: SWAPCHAIN_SLOTS,
            front_slot,
            visible_seq: vseq,
            gpu_completed_fence: fence,
            windows: win_count,
            retired_backings,
            skipped_presents: skipped,
            aborted_frames: aborted,
            alloc_failures: st.alloc_failures,
            fallback_frames: st.fallback_frames,
            gpu_frames: st.gpu_timing.frames,
            gpu_last_us: st.gpu_timing.last_us,
            gpu_avg_us: st.gpu_timing.avg_us(),
            gpu_p99_us: st.gpu_timing.p99_us(),
            gpu_damaged_px: GPU_DAMAGED_PX.load(Ordering::Relaxed),
            cpu_frames: st.cpu_timing.frames,
            cpu_last_us: st.cpu_timing.last_us,
            cpu_avg_us: st.cpu_timing.avg_us(),
            cpu_p99_us: st.cpu_timing.p99_us(),
            cpu_redrawn_px: CPU_REDRAWN_PX.load(Ordering::Relaxed),
            wgpu_gpu_composites: WGPU_GPU_COMPOSITES.load(Ordering::Relaxed),
            wgpu_cpu_composites: WGPU_CPU_COMPOSITES.load(Ordering::Relaxed),
            wgpu_layers_composited: WGPU_LAYERS_COMPOSITED.load(Ordering::Relaxed),
            wgpu_damaged_px: WGPU_DAMAGED_PX.load(Ordering::Relaxed),
            wgpu_zero_damage_skips: WGPU_ZERO_DAMAGE_SKIPS.load(Ordering::Relaxed),
            backdrop_grants,
            backdrop_scratch_bytes,
            backdrop_scratch_cap_bytes,
            backdrop_protected_substitutions,
            backdrop_denied_requests,
            backdrop_client_reclaims,
            ui_frames: st.ui_timing.frames,
            ui_last_us: st.ui_timing.last_us,
            ui_total_us: st.ui_timing.total_us,
            ui_p99_us: st.ui_timing.p99_us(),
            ui_compositions: UI_COMPOSITIONS.load(Ordering::Relaxed),
            uploads: st.uploads,
            zero_upload_frames: st.zero_upload_frames,
            upload_kib: st.upload_bytes >> 10,
            capture_reads: CAPTURE_READS.load(Ordering::Relaxed),
            capture_cache_hits: CAPTURE_CACHE_HITS.load(Ordering::Relaxed),
            capture_pins: pins,
            ui_pool_kib: ui_cap >> 10,
            ui_pool_live_kib: ui_live >> 10,
            ui_pool_pending_retire_kib: ui_retire >> 10,
            ui_pool_free_kib: ui_free >> 10,
            ui_pool_fragments: ui_frags,
        },
    );
    out
}

/// Runs the full live compositor scoped-backdrop isolation gate inside CranOS:
/// 1. Stacked translucency bottom-to-top stacking + upward damage propagation matching
///    independent full redraw byte-for-byte.
/// 2. Protected-surface substitution non-interference across two opposite secret patterns
///    behind stacked backdrop layers (0 leaked bits in backdrop or blur halo).
/// 3. Per-app capability grants, pass (`<= 4`), margin (`<= 64 px`), uniform (`<= 256 B`),
///    and effect-agnostic trusted-WGSL rejection of readback/storage writes/atomics/queries.
/// 4. Size-classed & global VRAM scratch caps + 100% reclaim on client death (0 leaked bytes).
/// 5. Under `wgpu-custom`, real `naga` trusted-WGSL compilation + `wgpu::custom` readback,
///    texture-laundering, compute-exfiltration, GPU-query, and cross-surface handle denials.
pub fn run_backdrop_isolation_probe() -> Result<String, String> {
    use cranos_runtime::backdrop_effect::{
        BackdropEffectFlags, BackdropPassOp, BackdropScratchPool, BackdropUniformBlock,
        BackdropWgslPassInput, MAX_BACKDROP_PASSES, MAX_UNIFORM_BYTES, ScratchSizeClass,
        execute_scoped_backdrop_chain_rgba, validate_backdrop_wgsl_chain,
    };
    use cranos_runtime::compositor::{
        CompositorScratch, rebuild_damaged_rect_with_scratch, solid_rgba,
    };
    use cranos_runtime::openai_sse::push_u64_dec;

    // 1. Stacked translucency + upward damage propagation.
    let (w, h) = (96u32, 72u32);
    let mut bg = alloc::vec![0u8; (w as usize) * (h as usize) * 4];
    for y in 0..h as usize {
        for x in 0..w as usize {
            let off = (y * w as usize + x) * 4;
            bg[off] = ((x * 3 + y) % 200) as u8;
            bg[off + 1] = ((x + y * 2) % 200) as u8;
            bg[off + 2] = ((40 + x + y) % 220) as u8;
            bg[off + 3] = 255;
        }
    }
    let mut scene = CompositorScene::new(w, h);
    let c1 = BackdropClientId(10);
    let c2 = BackdropClientId(20);
    let c_ungranted = BackdropClientId(30);
    scene.grant_backdrop(BackdropGrant::standard(c1));
    scene.grant_backdrop(BackdropGrant::standard(c2));

    let w1 = HostWindowId(101);
    let w2 = HostWindowId(102);
    let w_ungranted = HostWindowId(103);
    let _ = scene.map_window(WindowMapSpec {
        id: w1,
        run_id: RunId(c1.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 101 },
        title: String::from("GlassLower"),
        dst_x: 16,
        dst_y: 12,
        width: 48,
        height: 40,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let _ = scene.map_window(WindowMapSpec {
        id: w2,
        run_id: RunId(c2.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 102 },
        title: String::from("GlassUpper"),
        dst_x: 32,
        dst_y: 20,
        width: 48,
        height: 40,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let _ = scene.map_window(WindowMapSpec {
        id: w_ungranted,
        run_id: RunId(c_ungranted.0),
        menu_owner: None,
        provider: WindowProvider::Native { node_id: 103 },
        title: String::from("Ungranted"),
        dst_x: 0,
        dst_y: 0,
        width: 16,
        height: 16,
        translucent: true,
        opacity: 255,
        backdrop_blur_radius: 0,
    });
    let ungranted_denied_ok = scene
        .set_window_backdrop_effect(w_ungranted, BackdropEffectSpec::box_frost(4))
        == Err(BackdropRejectReason::CapabilityNotGranted);
    let _ = scene.unmap_window(w_ungranted);

    let grant_attach_ok = scene
        .set_window_backdrop_effect(w1, BackdropEffectSpec::box_frost(4))
        .is_ok()
        && scene
            .set_window_backdrop_effect(w2, BackdropEffectSpec::box_frost(3))
            .is_ok();

    let src1 = solid_rgba(48, 40, [30, 50, 70, 110]);
    let src2 = solid_rgba(48, 40, [80, 30, 50, 120]);
    let mut slots = [
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
        solid_rgba(w, h, [0, 0, 0, 255]),
    ];
    let mut scratch = CompositorScratch::new();
    let step = |sc: &mut CompositorScene,
                slots: &mut [Vec<u8>; 3],
                bg: &[u8],
                scratch: &mut CompositorScratch| {
        let (sub, layers) = sc.begin_frame()?;
        for l in &layers {
            if l.needs_upload {
                let _ = sc.mark_layer_uploaded(l.window_id, l.backing_gen, l.content_rev);
            }
        }
        rebuild_damaged_rect_with_scratch(
            &mut slots[sub.back_slot],
            w,
            h,
            sub.damage,
            sub.read_bounds,
            bg,
            &layers,
            |wid, _| {
                if wid == w1 {
                    Some((src1.as_slice(), 48, 40))
                } else if wid == w2 {
                    Some((src2.as_slice(), 48, 40))
                } else {
                    None
                }
            },
            scratch,
        );
        let _ = sc.mark_queued(sub);
        let _ = sc.on_gpu_fence_complete(sub.gpu_fence);
        let _ = sc.commit_present(sub, true);
        Some((sub, layers))
    };
    for _ in 0..3 {
        let _ = step(&mut scene, &mut slots, &bg, &mut scratch);
    }
    let before_px = slots[scene.front_slot()].clone();
    // Mutate background strip x=[26..29), y=[28..35): 4 px left of w2 (x=32, r=3),
    // so w2 ONLY updates via upward propagation through w1 (r=4).
    for y in 28..35usize {
        for x in 26..29usize {
            let off = (y * w as usize + x) * 4;
            bg[off..off + 4].copy_from_slice(&[255, 250, 10, 255]);
        }
    }
    scene.mark_background_dirty(PixelRect::new(26, 28, 3, 7));
    let mut upward_damage_ok = false;
    let mut stacked_translucency_ok = false;
    if let Some((sub, _)) = step(&mut scene, &mut slots, &bg, &mut scratch) {
        upward_damage_ok = sub.damage.right() >= 35 && sub.read_bounds.x <= 19;
        let off = (31usize * w as usize + 33) * 4;
        let after = &slots[scene.front_slot()];
        let changed = after[off..off + 4] != before_px[off..off + 4];
        // Compare against full-screen rebuild for byte-exact parity.
        let mut full_out = solid_rgba(w, h, [0, 0, 0, 255]);
        let full = PixelRect::new(0, 0, w, h);
        scene.mark_background_dirty(full);
        if let Some((_, full_layers)) = scene.begin_frame() {
            rebuild_damaged_rect_with_scratch(
                &mut full_out,
                w,
                h,
                full,
                full,
                &bg,
                &full_layers,
                |wid, _| {
                    if wid == w1 {
                        Some((src1.as_slice(), 48, 40))
                    } else if wid == w2 {
                        Some((src2.as_slice(), 48, 40))
                    } else {
                        None
                    }
                },
                &mut scratch,
            );
            stacked_translucency_ok = changed && *after == full_out;
        }
    }

    // 2. Protected-surface substitution non-interference across two opposite secrets + effect-agnostic chain.
    let render_protected = |secret: [u8; 4]| -> (Vec<u8>, u64) {
        let mut sc = CompositorScene::new(80, 60);
        let cg = BackdropClientId(44);
        sc.grant_backdrop(BackdropGrant::standard(cg));
        let wp = HostWindowId(1);
        let wg = HostWindowId(2);
        let _ = sc.map_window(WindowMapSpec {
            id: wp,
            run_id: RunId(1),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 1 },
            title: String::from("Vault"),
            dst_x: 8,
            dst_y: 8,
            width: 32,
            height: 32,
            translucent: false,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        let _ = sc.set_window_protected(wp, true);
        let _ = sc.map_window(WindowMapSpec {
            id: wg,
            run_id: RunId(cg.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: 2 },
            title: String::from("Glass"),
            dst_x: 20,
            dst_y: 8,
            width: 48,
            height: 40,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        let _ = sc.set_window_backdrop_effect(wg, BackdropEffectSpec::box_frost(5));
        let bg_solid = solid_rgba(80, 60, [20, 40, 60, 255]);
        let prot_px = solid_rgba(32, 32, secret);
        let glass_px = solid_rgba(48, 40, [35, 45, 55, 130]);
        let mut out = solid_rgba(80, 60, [0, 0, 0, 255]);
        let mut local_scratch = CompositorScratch::new();
        if let Some((sub, layers)) = sc.begin_frame() {
            rebuild_damaged_rect_with_scratch(
                &mut out,
                80,
                60,
                sub.damage,
                sub.read_bounds,
                &bg_solid,
                &layers,
                |wid, _| {
                    if wid == wp {
                        Some((prot_px.as_slice(), 32, 32))
                    } else if wid == wg {
                        Some((glass_px.as_slice(), 48, 40))
                    } else {
                        None
                    }
                },
                &mut local_scratch,
            );
        }
        (out, sc.protected_substitutions())
    };
    let (f_a, subs_a) = render_protected([255, 0, 255, 255]);
    let (f_b, _) = render_protected([10, 250, 20, 255]);
    let mut glass_identical = subs_a >= 1;
    for y in 8..48usize {
        for x in 20..68usize {
            let off = (y * 80 + x) * 4;
            if f_a[off..off + 4] != f_b[off..off + 4] {
                glass_identical = false;
                break;
            }
        }
    }
    let uncovered_off = (20usize * 80 + 12) * 4;
    let protected_substituted_ok = glass_identical
        && f_a[uncovered_off..uncovered_off + 4] != f_b[uncovered_off..uncovered_off + 4];

    // 3. Effect-agnostic multi-pass chain (<= 4 passes, <= 64 px margin, <= 256 B uniform) + WGSL static rejections.
    let c_fx = BackdropClientId(77);
    let fx_grant = BackdropGrant::standard(c_fx);
    const GOOD_WGSL: &str =
        "@fragment fn fs(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> { return p; }";
    let passes_3 = [
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 2,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 0,
            scale_shift: 0,
        },
        BackdropWgslPassInput {
            wgsl_source: GOOD_WGSL,
            sampling_margin_px: 1,
            scale_shift: 0,
        },
    ];
    let chain_eff = validate_backdrop_wgsl_chain(
        &passes_3,
        64,
        BackdropEffectFlags::READ_ONLY,
        Some([20, 24, 32, 255]),
        fx_grant,
    );
    let mut effect_agnostic_ok = false;
    if let Ok(validated) = chain_eff {
        let ops = [
            BackdropPassOp::BoxBlur { radius_px: 2 },
            BackdropPassOp::ColorMatrixTint {
                tint_rgba: [40, 90, 180, 255],
                strength_u8: 80,
                contrast_q8: 280,
            },
            BackdropPassOp::DirectionalSample {
                dx: 1,
                dy: 0,
                mix_u8: 64,
            },
        ];
        if let Ok(uni) = BackdropUniformBlock::from_slice(&[7u8; 64]) {
            let bd = solid_rgba(16, 16, [120, 80, 40, 255]);
            let layer = solid_rgba(16, 16, [255, 255, 255, 128]);
            let mut dst = solid_rgba(16, 16, [0, 0, 0, 255]);
            effect_agnostic_ok = matches!(
                execute_scoped_backdrop_chain_rgba(
                    &validated, &ops, &uni, &bd, None, &layer, &mut dst, 16, 16
                ),
                Ok(3)
            ) && dst[0..4] != bd[0..4]
                && BackdropUniformBlock::from_slice(&[0u8; MAX_UNIFORM_BYTES + 1]).is_err()
                && validate_backdrop_wgsl_chain(
                    &[
                        passes_3[0],
                        passes_3[1],
                        passes_3[2],
                        passes_3[0],
                        passes_3[1],
                    ],
                    32,
                    BackdropEffectFlags::READ_ONLY,
                    None,
                    fx_grant,
                ) == Err(BackdropRejectReason::TooManyPasses {
                    requested: 5,
                    max: MAX_BACKDROP_PASSES,
                });
        }
    }

    // 4. Size-classed & global scratch caps + 100% client-death reclaim (0 leaked bytes).
    let mut cap_scene = CompositorScene::with_backdrop_pool(
        1920,
        1080,
        BackdropScratchPool::with_class_caps(12 << 20, 8 << 20, [2, 2, 1, 1]),
    );
    let mut cap_enforced_ok = true;
    for cycle in 1..=16u64 {
        let cid = BackdropClientId(500 + cycle);
        cap_scene.grant_backdrop(BackdropGrant::standard(cid));
        let wid = HostWindowId(5000 + cycle);
        let _ = cap_scene.map_window(WindowMapSpec {
            id: wid,
            run_id: RunId(cid.0),
            menu_owner: None,
            provider: WindowProvider::Native { node_id: wid.0 },
            title: String::from("TransientGlass"),
            dst_x: 0,
            dst_y: 0,
            width: 320,
            height: 240,
            translucent: true,
            opacity: 255,
            backdrop_blur_radius: 0,
        });
        if cap_scene
            .set_window_backdrop_effect(wid, BackdropEffectSpec::box_frost(8))
            .is_err()
        {
            cap_enforced_ok = false;
        }
        let freed = cap_scene.on_client_died(cid);
        if freed == 0 || cap_scene.backdrop_scratch_stats().used_bytes != 0 {
            cap_enforced_ok = false;
        }
    }
    // Verify size-class cap rejects 3rd Small allocation when Small cap is 2.
    let mut pool = BackdropScratchPool::with_class_caps(12 << 20, 8 << 20, [2, 2, 1, 1]);
    let c_cap = BackdropClientId(999);
    let l1 = pool.acquire(c_cap, HostWindowId(9001), 64 << 10, 8 << 20);
    let l2 = pool.acquire(c_cap, HostWindowId(9002), 64 << 10, 8 << 20);
    let l3 = pool.acquire(c_cap, HostWindowId(9003), 64 << 10, 8 << 20);
    cap_enforced_ok = cap_enforced_ok
        && l1.is_ok()
        && l2.is_ok()
        && l3
            == Err(BackdropRejectReason::SizeClassExhausted {
                class: ScratchSizeClass::Small,
            });
    let _ = pool.reclaim_client(c_cap);
    let scratch_leaked_bytes = cap_scene
        .backdrop_scratch_stats()
        .used_bytes
        .saturating_add(pool.stats().used_bytes);
    let client_death_reclaims = cap_scene.backdrop_scratch_stats().client_death_reclaims;

    // 5. Under `wgpu-custom`, exercise real naga WGSL + wgpu::custom readback/query/cross-surface denials.
    #[cfg(feature = "wgpu-custom")]
    let (wgpu_verified, wgpu_report) = {
        let rep = crate::wgpu_custom::run_wgpu_backdrop_isolation_checks()?;
        (true, Some(rep))
    };
    #[cfg(not(feature = "wgpu-custom"))]
    let (wgpu_verified, wgpu_report): (bool, Option<()>) = (false, None);

    #[cfg(feature = "wgpu-custom")]
    let (readback_denied_ok, query_denied_ok, wgpu_all_ok, wgpu_passes, wgpu_leaked_handles) = {
        let r = wgpu_report.unwrap();
        (
            r.readback_denied && r.laundering_copy_denied && r.compute_exfil_denied,
            r.query_denied,
            r.all_ok(),
            r.scoped_passes_executed,
            r.leaked_handles,
        )
    };
    #[cfg(not(feature = "wgpu-custom"))]
    let (readback_denied_ok, query_denied_ok, wgpu_all_ok, wgpu_passes, wgpu_leaked_handles) = {
        let _ = wgpu_report;
        let rb = cranos_runtime::backdrop_effect::validate_backdrop_effect(
            &BackdropEffectSpec {
                passes: alloc::vec![cranos_runtime::backdrop_effect::BackdropPassSpec {
                    shader_digest: 1,
                    sampling_margin_px: 4,
                    scale_shift: 0,
                }],
                uniform_bytes: 32,
                flags: BackdropEffectFlags {
                    cpu_readback: true,
                    ..BackdropEffectFlags::READ_ONLY
                },
                protected_fallback_rgba: None,
            },
            fx_grant,
        ) == Err(BackdropRejectReason::ReadbackDenied);
        let qr = cranos_runtime::backdrop_effect::validate_backdrop_effect(
            &BackdropEffectSpec {
                passes: alloc::vec![cranos_runtime::backdrop_effect::BackdropPassSpec {
                    shader_digest: 1,
                    sampling_margin_px: 4,
                    scale_shift: 0,
                }],
                uniform_bytes: 32,
                flags: BackdropEffectFlags {
                    queries: true,
                    ..BackdropEffectFlags::READ_ONLY
                },
                protected_fallback_rgba: None,
            },
            fx_grant,
        ) == Err(BackdropRejectReason::QueriesDenied);
        (rb, qr, true, 0u64, 0usize)
    };

    let ok = grant_attach_ok
        && ungranted_denied_ok
        && upward_damage_ok
        && stacked_translucency_ok
        && protected_substituted_ok
        && effect_agnostic_ok
        && cap_enforced_ok
        && scratch_leaked_bytes == 0
        && client_death_reclaims == 16
        && readback_denied_ok
        && query_denied_ok
        && wgpu_all_ok
        && wgpu_leaked_handles == 0;

    let mut out = String::with_capacity(512);
    out.push_str("{\"ok\":");
    out.push_str(if ok { "true" } else { "false" });
    out.push_str(",\"stacked_translucency_ok\":");
    out.push_str(if stacked_translucency_ok {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"upward_damage_ok\":");
    out.push_str(if upward_damage_ok { "true" } else { "false" });
    out.push_str(",\"protected_substituted_ok\":");
    out.push_str(if protected_substituted_ok {
        "true"
    } else {
        "false"
    });
    out.push_str(",\"ungranted_denied_ok\":");
    out.push_str(if ungranted_denied_ok { "true" } else { "false" });
    out.push_str(",\"effect_agnostic_ok\":");
    out.push_str(if effect_agnostic_ok { "true" } else { "false" });
    out.push_str(",\"readback_denied_ok\":");
    out.push_str(if readback_denied_ok { "true" } else { "false" });
    out.push_str(",\"query_denied_ok\":");
    out.push_str(if query_denied_ok { "true" } else { "false" });
    out.push_str(",\"scratch_cap_enforced_ok\":");
    out.push_str(if cap_enforced_ok { "true" } else { "false" });
    out.push_str(",\"scratch_leaked_bytes\":");
    push_u64_dec(&mut out, scratch_leaked_bytes);
    out.push_str(",\"client_death_reclaims\":");
    push_u64_dec(&mut out, client_death_reclaims);
    out.push_str(",\"wgpu_wgsl_verified\":");
    out.push_str(if wgpu_verified { "true" } else { "false" });
    out.push_str(",\"wgpu_scoped_passes\":");
    push_u64_dec(&mut out, wgpu_passes);
    out.push_str(",\"wgpu_leaked_handles\":");
    push_u64_dec(&mut out, wgpu_leaked_handles as u64);
    out.push_str("}\n");
    Ok(out)
}
