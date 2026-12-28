use alloc::string::String;
use core::sync::atomic::Ordering;

use crate::fb;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::vram_arbiter;
use cranos_runtime::backdrop_effect::DEFAULT_GLOBAL_SCRATCH_CAP_BYTES;
use cranos_runtime::compositor::{CompositorBackendKind, SWAPCHAIN_SLOTS};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    GpuCompositorStatusSnapshot, write_gpu_compositor_status_json_into,
};
use cranos_runtime::wgpu_batch::pack_pitched_bgra_to_u32;

use super::state::{
    CAPTURE_CACHE_HITS, CAPTURE_IN_FLIGHT, CAPTURE_READS, CAPTURE_SCRATCH, CPU_REDRAWN_PX,
    GPU_DAMAGED_PX, GPU_VISIBLE_SEQ, SHADOW_SYNCED_SEQ, STATE, UI_COMPOSITIONS,
    WGPU_CPU_COMPOSITES, WGPU_DAMAGED_PX, WGPU_GPU_COMPOSITES, WGPU_LAYERS_COMPOSITED,
    WGPU_ZERO_DAMAGE_SKIPS, lock_state,
};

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
