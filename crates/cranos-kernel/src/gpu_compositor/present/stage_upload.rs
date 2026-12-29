use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::compositor::CompositorBackendKind;
use cranos_runtime::vram_layout::TextureFootprint;
use cranos_runtime::wgpu_batch::{
    MAX_SCRATCH_RETAIN_BYTES, stage_rgba_pitched_into, trim_scratch_if_oversized,
};

use crate::{kprintln, nvgpu_exec, vram_arbiter};

use super::super::state::{
    DesktopLayerInput, GpuComposeOutcome, GpuCompositorState, INJECT_ALLOC_FAIL,
    PreparedLayerBacking, find_window_tex_idx,
};

// Uploads tightly packed RGBA8/BGRA8 rows into a Turing 256-byte-pitched VRAM texture,
// reusing `stage_scratch` when row pitch padding is required so steady-state uploads allocate
// zero kernel heap buffers and cap retained staging capacity.
pub(super) fn upload_rgba_pitched(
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

// 1a. Transactional VRAM pre-allocation & upload for any newly mapped or resized window
// BEFORE mutating `CompositorScene` or retiring any existing backing! If allocation or
// upload fails (including forced alloc failure on resize), the previous backing and scene
// stay 100% intact and the following repaint retries cleanly.
pub(super) fn prepare_new_layer_backings(
    st: &mut GpuCompositorState,
    layers: &[DesktopLayerInput<'_>],
) -> Result<(), GpuComposeOutcome> {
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
            return Err(GpuComposeOutcome::UseCpuFallback);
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
                return Err(GpuComposeOutcome::UseCpuFallback);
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
                return Err(GpuComposeOutcome::UseCpuFallback);
            }
        }
    }
    Ok(())
}

// 3. Upload ONLY changed textures (primary if dirty + existing layers with `needs_upload`).
pub(super) fn upload_dirty_textures(
    st: &mut GpuCompositorState,
    primary_rgba: &[u8],
    primary_content_rev: u64,
    layers: &[DesktopLayerInput<'_>],
    frame_uploads: &mut u64,
) -> Result<(), ()> {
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
                *frame_uploads += 1;
                st.uploads += 1;
                st.upload_bytes = st.upload_bytes.saturating_add(bytes);
            }
            Err(_) => return Err(()),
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
                    *frame_uploads += 1;
                    st.uploads += 1;
                    st.upload_bytes = st.upload_bytes.saturating_add(bytes);
                    st.scene.as_mut().unwrap().mark_layer_uploaded(
                        pl.window_id,
                        pl.backing_gen,
                        pl.content_rev,
                    );
                }
                Err(_) => return Err(()),
            }
        }
    }
    if *frame_uploads == 0 {
        st.zero_upload_frames += 1;
    }
    Ok(())
}
