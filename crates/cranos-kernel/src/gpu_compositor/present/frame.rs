use core::sync::atomic::Ordering;

use cranos_runtime::compositor::{CompositorBackendKind, FrameSubmission, PixelRect};
use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::gpu_comp_plan_work_scratch;

use crate::{cpu, fb, kprintln, nvgpu_ui, vram_arbiter};

use super::super::state::{
    DesktopLayerInput, GPU_DAMAGED_PX, GPU_VISIBLE_SEQ, GpuComposeOutcome, GpuCompositorState,
    lock_state,
};
use super::composite::composite_vram_frame;
use super::scene_sync::{FrameInputs, sync_scene_windows};
use super::stage_upload::{prepare_new_layer_backings, upload_dirty_textures};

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

    if let Err(outcome) = prepare_new_layer_backings(st, layers) {
        return outcome;
    }
    let mut frame_uploads = sync_scene_windows(
        st,
        FrameInputs {
            width,
            height,
            primary_content_rev,
            layers,
            focused_host_id,
            force_full,
        },
    );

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

    if upload_dirty_textures(
        st,
        primary_rgba,
        primary_content_rev,
        layers,
        &mut frame_uploads,
    )
    .is_err()
    {
        return abort_to_cpu_fallback(st, sub);
    }

    let Ok((back_va, back_pitch_bytes)) =
        composite_vram_frame(st, width, height, sub, scratch_region)
    else {
        return abort_to_cpu_fallback(st, sub);
    };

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
