use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use crate::cpu;
use crate::fb;
use crate::kprintln;
use crate::nvgpu_exec;
use crate::nvgpu_ui;
use crate::vram_arbiter;
use cranos_runtime::backdrop_effect::MAX_CUMULATIVE_MARGIN_PX;
use cranos_runtime::compositor::{
    CompositorBackendKind, FrameSubmission, PixelRect, WindowMapSpec, WindowProvider,
};
use cranos_runtime::focus_contract::{HostWindowId, RunId};
use cranos_runtime::kernel_fb_comp_vram_dbridge_hotpath::{
    gpu_comp_clamp_backdrop_radius, gpu_comp_clip_layer_blit, gpu_comp_plan_work_scratch,
};
use cranos_runtime::vram_layout::TextureFootprint;
use cranos_runtime::wgpu_batch::{
    MAX_SCRATCH_RETAIN_BYTES, stage_rgba_pitched_into, trim_scratch_if_oversized,
};

use super::state::{
    DesktopLayerInput, GPU_DAMAGED_PX, GPU_VISIBLE_SEQ, GpuComposeOutcome, GpuCompositorState,
    INJECT_ALLOC_FAIL, PreparedLayerBacking, RetainedWindowTexture, find_window_tex_idx,
    insert_window_tex_sorted, lock_state, retire_window_tex_for,
};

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
