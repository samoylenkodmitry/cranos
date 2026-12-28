use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::sync::{SpinMutex, SpinMutexGuard};
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::backdrop_effect::{
    BackdropClientId, BackdropEffectSpec, BackdropGrant, BackdropGrantTable, BackdropRejectReason,
    ValidatedBackdropEffect,
};
use cranos_runtime::compositor::{
    CompositorBackendKind, CompositorScene, PlannedLayer, SWAPCHAIN_SLOTS,
};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::p99_u64;
use cranos_runtime::vram_layout::TextureFootprint;
use cranos_runtime::wgpu_batch::{MAX_SCRATCH_RETAIN_BYTES, trim_scratch_if_oversized};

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

pub(super) struct RetainedVramTexture {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pitch_bytes: u32,
    pub(super) slice: UiVramSlice,
    pub(super) uploaded_rev: u64,
}

pub(super) struct RetainedWindowTexture {
    pub(super) host_id: HostWindowId,
    pub(super) backing_gen: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pitch_bytes: u32,
    pub(super) slice: UiVramSlice,
    pub(super) last_seen_content_rev: u64,
}

pub(super) struct PreparedLayerBacking {
    pub(super) host_id: HostWindowId,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) pitch_bytes: u32,
    pub(super) slice: UiVramSlice,
    pub(super) content_rev: u64,
    pub(super) uploaded_bytes: u64,
}

#[inline]
pub(super) fn find_window_tex_idx(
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

pub(super) fn insert_window_tex_sorted(
    textures: &mut Vec<RetainedWindowTexture>,
    wt: RetainedWindowTexture,
) {
    match textures.binary_search_by_key(&(wt.host_id.0, wt.backing_gen), |e| {
        (e.host_id.0, e.backing_gen)
    }) {
        Ok(idx) => textures[idx] = wt,
        Err(idx) => textures.insert(idx, wt),
    }
}

pub(super) fn retire_window_tex_for(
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

pub(super) struct CaptureScratch {
    pub(super) raw: Vec<u8>,
    pub(super) packed: Vec<u32>,
}

impl CaptureScratch {
    const fn new() -> Self {
        Self {
            raw: Vec::new(),
            packed: Vec::new(),
        }
    }

    pub(super) fn take(&mut self) -> (Vec<u8>, Vec<u32>) {
        (
            core::mem::take(&mut self.raw),
            core::mem::take(&mut self.packed),
        )
    }

    pub(super) fn put(&mut self, mut raw: Vec<u8>, mut packed: Vec<u32>) {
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

    pub(super) fn release(&mut self) {
        self.raw = Vec::new();
        self.packed = Vec::new();
    }
}

pub(super) struct FrameTimingRing {
    pub(super) samples: [u64; 128],
    pub(super) cursor: usize,
    pub(super) count: usize,
    pub(super) total_us: u64,
    pub(super) frames: u64,
    pub(super) last_us: u64,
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

    pub(super) fn record(&mut self, us: u64) {
        self.samples[self.cursor] = us;
        self.cursor = (self.cursor + 1) % self.samples.len();
        if self.count < self.samples.len() {
            self.count += 1;
        }
        self.total_us = self.total_us.saturating_add(us);
        self.frames = self.frames.saturating_add(1);
        self.last_us = us;
    }

    pub(super) fn avg_us(&self) -> u64 {
        self.total_us.checked_div(self.frames).unwrap_or(0)
    }

    pub(super) fn p99_us(&self) -> u64 {
        p99_u64(&self.samples[..self.count])
    }
}

pub(super) struct RetiredScene {
    pub(super) scene: CompositorScene,
    pub(super) swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    pub(super) primary_tex: Option<RetainedVramTexture>,
    pub(super) window_textures: Vec<RetainedWindowTexture>,
}

impl RetiredScene {
    pub(super) fn can_reclaim(&self) -> bool {
        self.scene.active_capture_lease_count() == 0
            && self.scene.gpu_completed_fence() >= self.scene.last_queued_fence()
    }

    pub(super) fn retire_all_into_pool(&mut self) {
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

pub(super) struct GpuCompositorState {
    pub(super) preferred_backend: CompositorBackendKind,
    pub(super) active_backend: CompositorBackendKind,
    pub(super) active_scene_gen: u64,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) swap_pitch_bytes: u32,
    pub(super) scene: Option<CompositorScene>,
    pub(super) swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    pub(super) primary_tex: Option<RetainedVramTexture>,
    pub(super) window_textures: Vec<RetainedWindowTexture>,
    pub(super) retired_scenes: Vec<RetiredScene>,
    pub(super) needs_full_gop_sync: bool,
    pub(super) cpu_needs_full_redraw: bool,
    pub(super) has_pending_retry: bool,
    pub(super) logged_gpu_active: bool,
    pub(super) gpu_timing: FrameTimingRing,
    pub(super) cpu_timing: FrameTimingRing,
    pub(super) ui_timing: FrameTimingRing,
    pub(super) uploads: u64,
    pub(super) zero_upload_frames: u64,
    pub(super) upload_bytes: u64,
    pub(super) alloc_failures: u64,
    pub(super) fallback_frames: u64,
    pub(super) backdrop_grants: BackdropGrantTable,
    pub(super) protected_windows: Vec<HostWindowId>,
    pub(super) backdrop_denied_requests: u64,
    pub(super) protected_substitutions: u64,
    pub(super) backdrop_client_reclaims: u64,
    pub(super) planned_scratch: Vec<PlannedLayer>,
    pub(super) ordered_ids_scratch: Vec<HostWindowId>,
    pub(super) stale_ids_scratch: Vec<HostWindowId>,
    pub(super) prepared_backings_scratch: Vec<PreparedLayerBacking>,
    pub(super) retire_slices_scratch: Vec<(UiVramSlice, u64)>,
    pub(super) upload_stage_scratch: Vec<u8>,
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

    pub(super) fn drain_retired_scenes(&mut self) {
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

    pub(super) fn retire_active_scene(&mut self) {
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

    pub(super) fn force_detach_all(&mut self) {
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

    pub(super) fn ensure_initialized(&mut self, width: u32, height: u32) -> Result<(), String> {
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

pub(super) static STATE: SpinMutex<GpuCompositorState> = SpinMutex::new(GpuCompositorState::new());
pub(super) static CAPTURE_SCRATCH: SpinMutex<CaptureScratch> =
    SpinMutex::new(CaptureScratch::new());
pub(super) static GPU_VISIBLE_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static SHADOW_SYNCED_SEQ: AtomicU64 = AtomicU64::new(0);
pub(super) static CAPTURE_READS: AtomicU64 = AtomicU64::new(0);
pub(super) static CAPTURE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static CAPTURE_IN_FLIGHT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(0);
pub(super) static INJECT_ALLOC_FAIL: AtomicBool = AtomicBool::new(false);
pub(super) static GPU_ACTIVE_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static PENDING_RETRY_HINT: AtomicBool = AtomicBool::new(false);
pub(super) static PREFERS_GPU_HINT: AtomicBool = AtomicBool::new(true);
pub(super) static CPU_FULL_REDRAW_HINT: AtomicBool = AtomicBool::new(false);

#[inline]
pub(super) fn sync_state_hints(st: &GpuCompositorState) {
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

pub(super) struct StateGuard<'a>(SpinMutexGuard<'a, GpuCompositorState>);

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
pub(super) fn lock_state() -> StateGuard<'static> {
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

pub(super) static UI_COMPOSITIONS: AtomicU64 = AtomicU64::new(0);

pub fn count_ui_composition() {
    UI_COMPOSITIONS.fetch_add(1, Ordering::Relaxed);
}

pub(super) static CPU_REDRAWN_PX: AtomicU64 = AtomicU64::new(0);
pub(super) static GPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
pub(super) static WGPU_GPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
pub(super) static WGPU_CPU_COMPOSITES: AtomicU64 = AtomicU64::new(0);
pub(super) static WGPU_LAYERS_COMPOSITED: AtomicU64 = AtomicU64::new(0);
pub(super) static WGPU_DAMAGED_PX: AtomicU64 = AtomicU64::new(0);
pub(super) static WGPU_ZERO_DAMAGE_SKIPS: AtomicU64 = AtomicU64::new(0);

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

#[allow(dead_code)]
pub(super) fn grant_backdrop_capability(grant: BackdropGrant) {
    let mut st = STATE.lock();
    st.backdrop_grants.grant(grant);
    if let Some(ref mut scene) = st.scene {
        scene.grant_backdrop(grant);
    }
}

#[allow(dead_code)]
pub(super) fn revoke_backdrop_capability(client_id: BackdropClientId) -> u64 {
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

#[allow(dead_code)]
pub(super) fn reclaim_dead_backdrop_client(client_id: BackdropClientId) -> u64 {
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

#[allow(dead_code)]
pub(super) fn set_window_protected(host_id: HostWindowId, protected: bool) {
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

#[allow(dead_code)]
pub(super) fn configure_window_backdrop(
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
