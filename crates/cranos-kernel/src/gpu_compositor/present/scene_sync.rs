use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compositor::{CompositorScene, PixelRect, WindowMapSpec, WindowProvider};
use cranos_runtime::focus_contract::{HostWindowId, RunId};

use crate::vram_arbiter;

use super::super::state::{
    DesktopLayerInput, GpuCompositorState, PreparedLayerBacking, RetainedWindowTexture,
    find_window_tex_idx, insert_window_tex_sorted, retire_window_tex_for,
};

pub(super) struct FrameInputs<'a> {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) primary_content_rev: u64,
    pub(super) layers: &'a [DesktopLayerInput<'a>],
    pub(super) focused_host_id: Option<HostWindowId>,
    pub(super) force_full: bool,
}

struct UploadCounters<'a> {
    uploads: &'a mut u64,
    upload_bytes: &'a mut u64,
    frame_uploads: &'a mut u64,
}

struct PreparedTarget {
    host_id: HostWindowId,
    backing_gen: u64,
    content_rev: u64,
}

fn commit_prepared_backing(
    scene: &mut CompositorScene,
    prepared: &mut Vec<PreparedLayerBacking>,
    window_textures: &mut Vec<RetainedWindowTexture>,
    counters: UploadCounters<'_>,
    target: PreparedTarget,
) {
    let Some(pos) = prepared.iter().position(|p| p.host_id == target.host_id) else {
        return;
    };
    let prep = prepared.swap_remove(pos);
    let _ = scene.mark_layer_uploaded(target.host_id, target.backing_gen, target.content_rev);
    *counters.frame_uploads += 1;
    *counters.uploads += 1;
    *counters.upload_bytes = counters.upload_bytes.saturating_add(prep.uploaded_bytes);
    insert_window_tex_sorted(
        window_textures,
        RetainedWindowTexture {
            host_id: target.host_id,
            backing_gen: target.backing_gen,
            width: prep.width,
            height: prep.height,
            pitch_bytes: prep.pitch_bytes,
            slice: prep.slice,
            last_seen_content_rev: prep.content_rev,
        },
    );
}

// 1b. Commit authoritative window list, geometry, and content revisions into CompositorScene.
pub(super) fn sync_scene_windows(st: &mut GpuCompositorState, inputs: FrameInputs<'_>) -> u64 {
    let FrameInputs {
        width,
        height,
        primary_content_rev,
        layers,
        focused_host_id,
        force_full,
    } = inputs;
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
                        let rev = scene.window(layer.host_id).map_or(1, |w| w.content_rev);
                        commit_prepared_backing(
                            scene,
                            &mut st.prepared_backings_scratch,
                            &mut st.window_textures,
                            UploadCounters {
                                uploads: &mut st.uploads,
                                upload_bytes: &mut st.upload_bytes,
                                frame_uploads: &mut frame_uploads,
                            },
                            PreparedTarget {
                                host_id: layer.host_id,
                                backing_gen: new_gen,
                                content_rev: rev,
                            },
                        );
                    }
                } else {
                    let rev = scene.window(layer.host_id).map_or(1, |w| w.content_rev);
                    commit_prepared_backing(
                        scene,
                        &mut st.prepared_backings_scratch,
                        &mut st.window_textures,
                        UploadCounters {
                            uploads: &mut st.uploads,
                            upload_bytes: &mut st.upload_bytes,
                            frame_uploads: &mut frame_uploads,
                        },
                        PreparedTarget {
                            host_id: layer.host_id,
                            backing_gen: cur_gen,
                            content_rev: rev,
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
                if let Some((backing_gen, content_rev)) = scene
                    .window(layer.host_id)
                    .map(|w| (w.backing_gen, w.content_rev))
                {
                    commit_prepared_backing(
                        scene,
                        &mut st.prepared_backings_scratch,
                        &mut st.window_textures,
                        UploadCounters {
                            uploads: &mut st.uploads,
                            upload_bytes: &mut st.upload_bytes,
                            frame_uploads: &mut frame_uploads,
                        },
                        PreparedTarget {
                            host_id: layer.host_id,
                            backing_gen,
                            content_rev,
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
    frame_uploads
}
