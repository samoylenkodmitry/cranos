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

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::sync::SpinMutex;
use crate::vram_arbiter::{self, UiVramSlice};
use cranos_runtime::compositor::{
    CompositorBackendKind, CompositorScene, PixelRect, SWAPCHAIN_SLOTS, WindowMapSpec,
    WindowProvider,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::vram_layout::TextureFootprint;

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
        if self.frames == 0 {
            0
        } else {
            self.total_us / self.frames
        }
    }

    fn p99_us(&self) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let mut vals: Vec<u64> = self.samples[..self.count].to_vec();
        vals.sort_unstable();
        let idx = ((vals.len() * 99) / 100).min(vals.len() - 1);
        vals[idx]
    }
}

struct GpuCompositorState {
    preferred_backend: CompositorBackendKind,
    active_backend: CompositorBackendKind,
    width: u32,
    height: u32,
    swap_pitch_bytes: u32,
    scene: Option<CompositorScene>,
    swap_slots: [Option<UiVramSlice>; SWAPCHAIN_SLOTS],
    primary_tex: Option<RetainedVramTexture>,
    window_textures: Vec<RetainedWindowTexture>,
    needs_full_gop_sync: bool,
    has_pending_retry: bool,
    logged_gpu_active: bool,
    gpu_timing: FrameTimingRing,
    cpu_timing: FrameTimingRing,
    uploads: u64,
    zero_upload_frames: u64,
    upload_bytes: u64,
    alloc_failures: u64,
    fallback_frames: u64,
}

impl GpuCompositorState {
    const fn new() -> Self {
        Self {
            preferred_backend: CompositorBackendKind::GpuTexturedQuad,
            active_backend: CompositorBackendKind::CpuReference,
            width: 0,
            height: 0,
            swap_pitch_bytes: 0,
            scene: None,
            swap_slots: [None; SWAPCHAIN_SLOTS],
            primary_tex: None,
            window_textures: Vec::new(),
            needs_full_gop_sync: true,
            has_pending_retry: false,
            logged_gpu_active: false,
            gpu_timing: FrameTimingRing::new(),
            cpu_timing: FrameTimingRing::new(),
            uploads: 0,
            zero_upload_frames: 0,
            upload_bytes: 0,
            alloc_failures: 0,
            fallback_frames: 0,
        }
    }

    fn release_all_vram(&mut self) {
        for slot in &mut self.swap_slots {
            if let Some(s) = slot.take() {
                vram_arbiter::retire_persistent_ui(s.pool_alloc_id, 0, None);
            }
        }
        if let Some(p) = self.primary_tex.take() {
            vram_arbiter::retire_persistent_ui(p.slice.pool_alloc_id, 0, None);
        }
        for wt in self.window_textures.drain(..) {
            vram_arbiter::retire_persistent_ui(wt.slice.pool_alloc_id, 0, None);
        }
        vram_arbiter::reclaim_persistent_ui(u64::MAX, &[0, 0, 0]);
        self.scene = None;
        self.width = 0;
        self.height = 0;
        self.swap_pitch_bytes = 0;
        self.needs_full_gop_sync = true;
        self.has_pending_retry = false;
        self.active_backend = CompositorBackendKind::CpuReference;
        GPU_VISIBLE_SEQ.store(0, Ordering::Release);
        SHADOW_SYNCED_SEQ.store(0, Ordering::Release);
    }

    fn ensure_initialized(&mut self, width: u32, height: u32) -> Result<(), String> {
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
        let bundle = vram_arbiter::alloc_persistent_ui_bundle(&reqs, false, 1)?;
        // Bundle succeeded -> cleanly retire any old resources (e.g. previous resolution).
        self.release_all_vram();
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
        self.scene = Some(CompositorScene::new(width, height));
        self.needs_full_gop_sync = true;
        Ok(())
    }
}

static STATE: SpinMutex<GpuCompositorState> = SpinMutex::new(GpuCompositorState::new());
static GPU_VISIBLE_SEQ: AtomicU64 = AtomicU64::new(0);
static SHADOW_SYNCED_SEQ: AtomicU64 = AtomicU64::new(0);
static CAPTURE_READS: AtomicU64 = AtomicU64::new(0);
static CAPTURE_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static INJECT_ALLOC_FAIL: AtomicBool = AtomicBool::new(false);

/// Tears down GPU compositor VRAM allocations cleanly on GPU detach/unload.
pub fn on_gpu_detach() {
    let mut st = STATE.lock();
    st.release_all_vram();
    st.logged_gpu_active = false;
}

/// Returns `true` when the GPU compositor is actively presenting the daily desktop.
pub fn is_gpu_active() -> bool {
    STATE.lock().active_backend == CompositorBackendKind::GpuTexturedQuad
}

/// Returns `true` if a previous GPU frame deferred (`skipped_busy`) and needs an immediate retry.
pub fn has_pending_retry() -> bool {
    STATE.lock().has_pending_retry
}

/// Records CPU reference compositor frame duration (microseconds) for paired telemetry.
pub fn record_cpu_frame_us(us: u64) {
    let mut st = STATE.lock();
    st.active_backend = CompositorBackendKind::CpuReference;
    st.cpu_timing.record(us);
    // CPU path rendered straight into `fb.shadow`, so GPU shadow sync is not stale.
    let cur = GPU_VISIBLE_SEQ.load(Ordering::Acquire);
    SHADOW_SYNCED_SEQ.store(cur, Ordering::Release);
}

/// Selects the preferred compositor backend (`cpu_reference` or `gpu_textured_quad`).
pub fn set_preferred_backend(kind: CompositorBackendKind) {
    let mut st = STATE.lock();
    st.preferred_backend = kind;
    if kind == CompositorBackendKind::CpuReference {
        st.active_backend = CompositorBackendKind::CpuReference;
        st.has_pending_retry = false;
    } else {
        st.needs_full_gop_sync = true;
    }
}

/// Arms a one-shot transactional allocation failure for live recovery verification.
pub fn inject_next_alloc_failure() {
    INJECT_ALLOC_FAIL.store(true, Ordering::Release);
}

/// Uploads tightly packed RGBA8/BGRA8 rows into a Turing 256-byte-pitched VRAM texture.
fn upload_rgba_pitched(
    dst_va: u64,
    pitch_bytes: u32,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<u64, String> {
    let row_bytes = (width as usize).saturating_mul(4);
    let pitch = pitch_bytes as usize;
    let total_src = row_bytes.saturating_mul(height as usize);
    if rgba.len() < total_src || pitch < row_bytes {
        return Err(String::from("source surface buffer smaller than geometry"));
    }
    if pitch == row_bytes {
        nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(dst_va, &rgba[..total_src]))?;
        return Ok(total_src as u64);
    }
    let mut staged = vec![0u8; pitch.saturating_mul(height as usize)];
    for y in 0..height as usize {
        let s = y * row_bytes;
        let d = y * pitch;
        staged[d..d + row_bytes].copy_from_slice(&rgba[s..s + row_bytes]);
    }
    nvgpu_exec::with_compute(|st| st.upload_bytes_to_vram(dst_va, &staged))?;
    Ok(staged.len() as u64)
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
    let mut guard = STATE.lock();
    let st = &mut *guard;
    if st.preferred_backend == CompositorBackendKind::CpuReference {
        return GpuComposeOutcome::UseCpuFallback;
    }
    if !vram_arbiter::can_submit_ui_gpu() {
        st.fallback_frames += 1;
        return GpuComposeOutcome::UseCpuFallback;
    }
    if let Err(e) = st.ensure_initialized(width, height) {
        st.alloc_failures += 1;
        st.fallback_frames += 1;
        kprintln!("[gpu-compositor] alloc failed (keeping fallback intact): {}", e);
        return GpuComposeOutcome::UseCpuFallback;
    }

    // 1. Sync authoritative window list, geometry, and content revisions into CompositorScene.
    let mut retire_ids: Vec<(u64, u64)> = Vec::new();
    let ordered_ids: Vec<HostWindowId> = layers.iter().map(|l| l.host_id).collect();
    {
        let scene = st.scene.as_mut().unwrap();
        // Unmap windows no longer present.
        let stale_ids: Vec<HostWindowId> = scene
            .windows()
            .iter()
            .filter(|w| !ordered_ids.contains(&w.id))
            .map(|w| w.id)
            .collect();
        for sid in stale_ids {
            let rf = scene.active_retire_fence();
            scene.unmap_window(sid);
            for wt in &st.window_textures {
                if wt.host_id == sid {
                    retire_ids.push((wt.slice.pool_alloc_id, rf));
                }
            }
            st.window_textures.retain(|wt| wt.host_id != sid);
        }

        // Map, show/hide, move, resize, or mark content dirty for every live router window.
        for layer in layers {
            if let Some((mut cur_gen, ex_w, ex_h)) = scene
                .window(layer.host_id)
                .map(|e| (e.backing_gen, e.surface_w, e.surface_h))
            {
                let _ = scene.set_visible(layer.host_id, layer.visible);
                if ex_w != layer.width || ex_h != layer.height {
                    let rf = scene.active_retire_fence();
                    if let Some(new_gen) =
                        scene.resize_window(layer.host_id, layer.width, layer.height)
                    {
                        cur_gen = new_gen;
                        for wt in &st.window_textures {
                            if wt.host_id == layer.host_id && wt.backing_gen != new_gen {
                                retire_ids.push((wt.slice.pool_alloc_id, rf));
                            }
                        }
                        st.window_textures
                            .retain(|wt| wt.host_id != layer.host_id || wt.backing_gen == new_gen);
                    }
                }
                let _ = scene.move_window(layer.host_id, layer.dst_x, layer.dst_y);
                let seen_rev = st
                    .window_textures
                    .iter()
                    .find(|wt| wt.host_id == layer.host_id && wt.backing_gen == cur_gen)
                    .map_or(0, |wt| wt.last_seen_content_rev);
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
                    opacity: 255,
                    backdrop_blur_radius: layer.backdrop_blur_radius,
                });
                if !layer.visible {
                    let _ = scene.set_visible(layer.host_id, false);
                }
            }
        }
        scene.sync_z_order(&ordered_ids, focused_host_id);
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
    for (alloc_id, rf) in retire_ids {
        vram_arbiter::retire_persistent_ui(alloc_id, rf, None);
    }

    // 2. Plan frame via shared CompositorScene.
    let Some((sub, planned)) = st.scene.as_mut().unwrap().begin_frame() else {
        st.has_pending_retry = false;
        return GpuComposeOutcome::Idle;
    };

    // 3. Upload ONLY changed textures (primary if dirty + layers with `needs_upload == true`).
    let mut frame_uploads = 0u64;
    if let Some(ref mut ptex) = st.primary_tex
        && ptex.uploaded_rev != primary_content_rev
    {
        match upload_rgba_pitched(
            ptex.slice.gpu_va,
            ptex.pitch_bytes,
            ptex.width,
            ptex.height,
            primary_rgba,
        ) {
            Ok(bytes) => {
                ptex.uploaded_rev = primary_content_rev;
                frame_uploads += 1;
                st.uploads += 1;
                st.upload_bytes = st.upload_bytes.saturating_add(bytes);
            }
            Err(_) => {
                if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                    vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
                }
                st.fallback_frames += 1;
                return GpuComposeOutcome::UseCpuFallback;
            }
        }
    }

    for pl in &planned {
        let has_tex = st
            .window_textures
            .iter()
            .any(|wt| wt.host_id == pl.window_id && wt.backing_gen == pl.backing_gen);
        if !pl.needs_upload && has_tex {
            continue;
        }
        let Some(input) = layers.iter().find(|l| l.host_id == pl.window_id) else {
            continue;
        };
        if !has_tex {
            if INJECT_ALLOC_FAIL.swap(false, Ordering::AcqRel) {
                if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                    vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
                }
                st.alloc_failures += 1;
                st.fallback_frames += 1;
                return GpuComposeOutcome::UseCpuFallback;
            }
            let Some(fp) = TextureFootprint::compute(input.width, input.height, 4, false) else {
                continue;
            };
            let slice = match vram_arbiter::alloc_persistent_ui(
                fp.pitch_size,
                4096,
                0,
                false,
                pl.backing_gen,
            ) {
                Ok(s) => s,
                Err(e) => {
                    if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                        vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
                    }
                    st.alloc_failures += 1;
                    st.fallback_frames += 1;
                    kprintln!(
                        "[gpu-compositor] window tex alloc failed (aborted cleanly): {}",
                        e
                    );
                    return GpuComposeOutcome::UseCpuFallback;
                }
            };
            st.window_textures.push(RetainedWindowTexture {
                host_id: pl.window_id,
                backing_gen: pl.backing_gen,
                width: input.width,
                height: input.height,
                pitch_bytes: fp.pitch_bytes as u32,
                slice,
                last_seen_content_rev: 0,
            });
        }
        if let Some(wt) = st
            .window_textures
            .iter_mut()
            .find(|wt| wt.host_id == pl.window_id && wt.backing_gen == pl.backing_gen)
        {
            match upload_rgba_pitched(
                wt.slice.gpu_va,
                wt.pitch_bytes,
                wt.width,
                wt.height,
                input.rgba,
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
                Err(_) => {
                    if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                        vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
                    }
                    st.fallback_frames += 1;
                    return GpuComposeOutcome::UseCpuFallback;
                }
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
    let rb_bytes = (rb.width as u64).saturating_mul(rb.height as u64).saturating_mul(4);
    let rb_aligned = (rb_bytes + 4095) & !4095;
    let use_work_scratch = rb != sub.damage
        && nvgpu_ui::gop_scratch_region()
            .is_some_and(|(_, scr_bytes)| rb_aligned.saturating_mul(2) <= scr_bytes);
    let (target_va, target_pitch_px, ox, oy, b_x0, b_y0, b_x1, b_y1) = if use_work_scratch {
        let (scr_va, scr_bytes) = nvgpu_ui::gop_scratch_region().unwrap();
        let work_va = scr_va + (scr_bytes - rb_aligned);
        (work_va, rb.width, rb.x as i32, rb.y as i32, 0u32, 0u32, rb.width, rb.height)
    } else {
        (back_va, back_pitch_px, 0i32, 0i32, rb.x, rb.y, rb.right(), rb.bottom())
    };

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
        255,
    )
    .is_err()
    {
        if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
            vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
        }
        st.fallback_frames += 1;
        return GpuComposeOutcome::UseCpuFallback;
    }

    for pl in &planned {
        let Some(wt) = st
            .window_textures
            .iter()
            .find(|wt| wt.host_id == pl.window_id && wt.backing_gen == pl.backing_gen)
        else {
            continue;
        };
        let Some(dst_bounds) = PixelRect::clip_signed(
            pl.dst_x,
            pl.dst_y,
            pl.dst_x.saturating_add(pl.src_crop.width as i32),
            pl.dst_y.saturating_add(pl.src_crop.height as i32),
            width,
            height,
        ) else {
            continue;
        };
        let Some(vis) = dst_bounds.intersect(rb) else {
            continue;
        };
        let src_x = pl.src_crop.x + (vis.x as i32 - pl.dst_x) as u32;
        let src_y = pl.src_crop.y + (vis.y as i32 - pl.dst_y) as u32;
        let td_x = (vis.x as i32 - ox) as u32;
        let td_y = (vis.y as i32 - oy) as u32;
        let tex_pitch_px = wt.pitch_bytes / 4;
        if pl.backdrop_blur_radius > 0
            && nvgpu_ui::frost_vram_rect(
                target_va,
                target_pitch_px,
                wt.slice.gpu_va,
                tex_pitch_px,
                td_x,
                td_y,
                src_x,
                src_y,
                vis.width,
                vis.height,
                b_x0,
                b_y0,
                b_x1,
                b_y1,
                pl.backdrop_blur_radius,
                pl.opacity,
            )
            .is_err()
        {
            if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
            }
            st.fallback_frames += 1;
            return GpuComposeOutcome::UseCpuFallback;
        }
        if nvgpu_ui::composite_vram_rect(
            target_va,
            target_pitch_px,
            wt.slice.gpu_va,
            tex_pitch_px,
            td_x,
            td_y,
            src_x,
            src_y,
            vis.width,
            vis.height,
            pl.translucent,
            is_bgrx,
            pl.opacity,
        )
        .is_err()
        {
            if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
            }
            st.fallback_frames += 1;
            return GpuComposeOutcome::UseCpuFallback;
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
            255,
        );
        if copy_res.is_err() {
            if let Some(ab) = st.scene.as_mut().unwrap().abort_frame(sub) {
                vram_arbiter::clamp_aborted_ui_fence(ab.aborted_fence, ab.fallback_fence);
            }
            st.fallback_frames += 1;
            return GpuComposeOutcome::UseCpuFallback;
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
        st.has_pending_retry = false;
        st.active_backend = CompositorBackendKind::GpuTexturedQuad;
        st.gpu_timing.record(elapsed_us);
        let vseq = st.scene.as_ref().unwrap().visible_seq();
        GPU_VISIBLE_SEQ.store(vseq, Ordering::Release);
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
/// Acquires an opaque single-use [`CaptureLease`] pinning the front slot immutable across
/// concurrent flips, downloads once per unique `visible_seq`, and releases the lease.
pub fn sync_front_to_shadow_if_needed() {
    let cur_seq = GPU_VISIBLE_SEQ.load(Ordering::Acquire);
    if cur_seq == 0 {
        return;
    }
    if SHADOW_SYNCED_SEQ.load(Ordering::Acquire) == cur_seq {
        CAPTURE_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if !nvgpu_ui::is_ready() || !vram_arbiter::can_submit_ui_gpu() {
        return;
    }

    // Acquire opaque CaptureLease under short lock, then run PCIe readback OUTSIDE the lock
    // while `lease` pins `slot` immutable!
    let (lease, slot_va, pitch_bytes, width, height) = {
        let mut guard = STATE.lock();
        let st = &mut *guard;
        let Some(ref mut scene) = st.scene else {
            return;
        };
        if scene.visible_seq() == 0 {
            return;
        }
        let lease = scene.acquire_capture_lease();
        let Some(slot_slice) = st.swap_slots[lease.slot()] else {
            let _ = scene.release_capture_lease(lease);
            return;
        };
        (lease, slot_slice.gpu_va, st.swap_pitch_bytes, st.width, st.height)
    };

    let pitch = pitch_bytes as usize;
    let w = width as usize;
    let h = height as usize;
    let mut raw = vec![0u8; pitch.saturating_mul(h)];
    let dl_ok = nvgpu_exec::with_compute(|st| st.download_bytes_from_vram(slot_va, &mut raw)).is_ok();
    if dl_ok {
        let mut packed = vec![0u32; w.saturating_mul(h)];
        for y in 0..h {
            let row_off = y * pitch;
            for x in 0..w {
                let p = row_off + x * 4;
                packed[y * w + x] = u32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
            }
        }
        fb::write_shadow_pixels_no_seq(&packed);
        SHADOW_SYNCED_SEQ.store(lease.visible_seq(), Ordering::Release);
        CAPTURE_READS.fetch_add(1, Ordering::Relaxed);
    }

    let mut st = STATE.lock();
    if let Some(ref mut scene) = st.scene {
        let _ = scene.release_capture_lease(lease);
        let pins = scene.slot_capture_pins();
        vram_arbiter::reclaim_persistent_ui(scene.gpu_completed_fence(), &pins);
    }
}

/// Live JSON telemetry for `GET /gpu/compositor` (backend, sequence, timings, VRAM pool, pins).
pub fn status_json() -> String {
    let st = STATE.lock();
    let (vseq, fence, front_slot, skipped, aborted, pins, win_count, retired_backings) =
        st.scene.as_ref().map_or((0, 0, 0, 0, 0, [0, 0, 0], 0, 0), |sc| {
            (
                sc.visible_seq(),
                sc.gpu_completed_fence(),
                sc.front_slot(),
                sc.skipped_presents(),
                sc.aborted_frames(),
                sc.slot_capture_pins(),
                sc.windows().len(),
                sc.retired_backings().len(),
            )
        });
    let (ui_cap, ui_live, ui_retire, ui_free, ui_frags) = vram_arbiter::persistent_pool_stats();
    format!(
        "{{\"backend\":\"{}\",\"preferred_backend\":\"{}\",\"gpu_attached\":{},\"width\":{},\"height\":{},\"swap_slots\":{},\"front_slot\":{},\"visible_seq\":{},\"gpu_completed_fence\":{},\"windows\":{},\"retired_backings\":{},\"skipped_presents\":{},\"aborted_frames\":{},\"alloc_failures\":{},\"fallback_frames\":{},\"gpu_frames\":{},\"gpu_last_us\":{},\"gpu_avg_us\":{},\"gpu_p99_us\":{},\"cpu_frames\":{},\"cpu_last_us\":{},\"cpu_avg_us\":{},\"cpu_p99_us\":{},\"uploads\":{},\"zero_upload_frames\":{},\"upload_kib\":{},\"capture_reads\":{},\"capture_cache_hits\":{},\"capture_pins\":[{},{},{}],\"ui_pool_kib\":{},\"ui_pool_live_kib\":{},\"ui_pool_pending_retire_kib\":{},\"ui_pool_free_kib\":{},\"ui_pool_fragments\":{}}}\n",
        st.active_backend.as_str(),
        st.preferred_backend.as_str(),
        nvgpu_ui::is_ready(),
        st.width,
        st.height,
        SWAPCHAIN_SLOTS,
        front_slot,
        vseq,
        fence,
        win_count,
        retired_backings,
        skipped,
        aborted,
        st.alloc_failures,
        st.fallback_frames,
        st.gpu_timing.frames,
        st.gpu_timing.last_us,
        st.gpu_timing.avg_us(),
        st.gpu_timing.p99_us(),
        st.cpu_timing.frames,
        st.cpu_timing.last_us,
        st.cpu_timing.avg_us(),
        st.cpu_timing.p99_us(),
        st.uploads,
        st.zero_upload_frames,
        st.upload_bytes >> 10,
        CAPTURE_READS.load(Ordering::Relaxed),
        CAPTURE_CACHE_HITS.load(Ordering::Relaxed),
        pins[0],
        pins[1],
        pins[2],
        ui_cap >> 10,
        ui_live >> 10,
        ui_retire >> 10,
        ui_free >> 10,
        ui_frags,
    )
}
