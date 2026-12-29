use alloc::vec::Vec;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::RESIZE;
use cranos_runtime::window_protocol_v2::{PLACE, STATE_ACTIVATED, is_placeholder, place_event};
use cranpose_ui::ImageBitmap;

use crate::live_window::{
    FrameToBuild, V2_HOST_WINDOWS, push_v2_event_by_host_id, v2_window_state,
};

pub(super) struct FrameApplyCtx<'a> {
    pub(super) work_w: f32,
    pub(super) work_h: f32,
    pub(super) hw_fb: &'a mut crate::fb::Framebuffer,
    pub(super) ui: &'a mut crate::cranpose_host::CranposeHost,
    pub(super) show_cursor: bool,
}

pub(super) fn apply_built_frames(
    frames_to_build: &mut Vec<FrameToBuild>,
    ctx: &mut FrameApplyCtx<'_>,
) -> bool {
    let mut changed = false;
    for FrameToBuild {
        host_id: hid,
        commit_seq: seq,
        geom_w: gw,
        geom_h: gh,
        picture,
        bar,
        can_fb,
        chosen,
    } in frames_to_build.drain(..)
    {
        if can_fb
            && let Some(ws) = v2_window_state(hid)
            && ctx.ui.fast_blit_window_body_by_state(
                ws,
                bar,
                picture.width,
                picture.height,
                &picture.pixels,
                ctx.hw_fb,
                ctx.show_cursor,
            )
        {
            let mut st = V2_HOST_WINDOWS.lock();
            if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == hid) {
                hw.bitmap_seq = seq;
            }
            continue;
        }
        if let Ok(img) = ImageBitmap::from_rgba8(picture.width, picture.height, picture.pixels) {
            if let Some(state) = v2_window_state(hid) {
                ctx.ui.use_scene(state);
            }
            let mut answer = None;
            let mut st = V2_HOST_WINDOWS.lock();
            let activated = if st.focused == Some(hid) {
                STATE_ACTIVATED
            } else {
                0
            };
            let rect_of = |id| st.windows.iter().find(|w| w.host_id == id).map(|w| w.rect);
            let owner = st
                .windows
                .iter()
                .find(|w| w.host_id == hid)
                .and_then(|w| w.parent_host_id)
                .and_then(rect_of);
            if let Some(hw) = st.windows.iter_mut().find(|w| w.host_id == hid) {
                let first = hw.bitmap.is_none();
                hw.bitmap = Some(img);
                (hw.bitmap_seq, hw.scene_seq) = (seq, seq);
                hw.frame_geom_w = gw;
                hw.frame_geom_h = gh;
                if (first || chosen) && !hw.maximized && !hw.fullscreen {
                    let before = (hw.rect.w, hw.rect.h);
                    if first && !hw.is_overlay() {
                        hw.place(owner, (gw, gh), ctx.work_w, ctx.work_h);
                    } else {
                        hw.fit((gw, gh), ctx.work_w, ctx.work_h);
                    }
                    if !hw.is_overlay() {
                        // The window can be smaller or larger than the program wants.
                        hw.last_sent_resize = hw.body();
                        answer = Some(hw.last_sent_resize)
                            .filter(|&body| body != (gw, gh) && !is_placeholder((gw, gh)));
                    }
                    if first || before != (hw.rect.w, hw.rect.h) {
                        st.layout_rev = st.layout_rev.wrapping_add(1);
                    }
                }
                changed = true;
            }
            drop(st);
            if let Some((w, h)) = answer {
                let _ = push_v2_event_by_host_id(hid, RESIZE, w, h, activated);
            }
        }
    }
    changed
}

pub(super) fn tell_v2_places(work: (u32, u32)) {
    let mut moved: SmallCopyBatch<(HostWindowId, (u32, u32, u64)), 16> = SmallCopyBatch::new();
    for w in &mut V2_HOST_WINDOWS.lock().windows {
        let (x, y) = w.picture_pos();
        let place = Some(((x as i32, y as i32), work));
        if w.told_place != place && !w.is_overlay() {
            w.told_place = place;
            moved.push((w.host_id, place_event((x as i32, y as i32), work)));
        }
    }
    moved.for_each(|(host_id, (a, b, work))| {
        let _ = push_v2_event_by_host_id(host_id, PLACE, a, b, work);
    });
}
