use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::assign_str_reuse;
use cranos_runtime::surface::Binding;
use cranos_runtime::window_protocol_v2::{LogicalRect, Placeholder};

use crate::cpu;
use crate::desktop::WinRect;
use crate::live_window::{
    FrameToBuild, USUAL_SIZE, V2HostWindow, V2HostWindowsState, V2WindowSnapshot,
};

pub(super) struct ReconcileCtx<'a> {
    pub(super) work_w: f32,
    pub(super) work_h: f32,
    pub(super) work_rect: LogicalRect,
    pub(super) rec_binding: Option<Binding>,
    pub(super) allow_fast_blit: bool,
    pub(super) has_popover: bool,
    pub(super) ui: &'a mut crate::cranpose_host::CranposeHost,
    pub(super) newly_mapped: &'a mut Vec<HostWindowId>,
    pub(super) frames_to_build: &'a mut Vec<FrameToBuild>,
    pub(super) changed: bool,
}

pub(super) fn reconcile_snapshot_window(
    st: &mut V2HostWindowsState,
    sn: &V2WindowSnapshot,
    app_label: &str,
    ctx: &mut ReconcileCtx<'_>,
) {
    let is_overlay = matches!(sn.kind, WindowKind::Popup | WindowKind::Tooltip);
    let existing = st.windows.iter().position(|w| w.host_id == sn.host_id);
    let parent = sn
        .parent_host_id
        .and_then(|pid| st.windows.iter().find(|w| w.host_id == pid));
    let parent_rect = parent.map(|w| w.rect);
    let parent_picture = parent.map(V2HostWindow::picture_pos);
    let minimized = parent.is_some_and(|w| w.minimized);

    if let Some(idx) = existing {
        let hw = &mut st.windows[idx];
        if hw.title != sn.title
            || hw.app_id != sn.app_id
            || hw.app_label != app_label
            || hw.has_frame != sn.has_frame
            || hw.kind != sn.kind
            || hw.parent_host_id != sn.parent_host_id
            || hw.modal_scope != sn.modal_scope
        {
            assign_str_reuse(&mut hw.title, &sn.title);
            assign_str_reuse(&mut hw.app_id, &sn.app_id);
            assign_str_reuse(&mut hw.app_label, app_label);
            hw.refresh_display_title();
            hw.has_frame = sn.has_frame;
            hw.kind = sn.kind;
            hw.parent_host_id = sn.parent_host_id;
            hw.modal_scope = sn.modal_scope;
            ctx.changed = true;
        }
        hw.resizable = sn.resizable;
        hw.set_min_size(sn.min_size, ctx.work_w, ctx.work_h);
        let grew = hw.grow_to_least();
        hw.grab_input = sn.grab_input;
        if is_overlay && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor) {
            let clamped = LogicalRect {
                x: px as i32 + anc.x,
                y: py as i32 + anc.y,
                w: sn.front.as_ref().map_or(anc.w, |f| f.geom_w).max(1),
                h: sn.front.as_ref().map_or(anc.h, |f| f.geom_h).max(1),
            }
            .clamp_to_work_area(ctx.work_rect);
            let nr = WinRect {
                x: clamped.x as f32,
                y: clamped.y as f32,
                w: clamped.w as f32,
                h: clamped.h as f32,
            };
            if (hw.rect.x - nr.x).abs() > 0.5
                || (hw.rect.y - nr.y).abs() > 0.5
                || (hw.rect.w - nr.w).abs() > 0.5
                || (hw.rect.h - nr.h).abs() > 0.5
            {
                hw.rect = nr;
                st.layout_rev = st.layout_rev.wrapping_add(1);
                ctx.changed = true;
            }
        }
        if grew {
            st.layout_rev = st.layout_rev.wrapping_add(1);
            ctx.changed = true;
        }
    } else {
        let step = (st.windows.len() % 6) as f32;
        let (fw, fh) = sn
            .front
            .as_ref()
            .map_or(USUAL_SIZE, |f| (f.geom_w, f.geom_h));
        if let Some(Placeholder { size, since_ns }) = sn.placeholder {
            let ms = cpu::now_nanos().saturating_sub(since_ns) / 1_000_000;
            crate::kprintln!(
                "[window] {app_label}: the first picture had {}x{}, after {ms} ms it has {fw}x{fh}",
                size.0,
                size.1,
            );
        }
        let mut hw = V2HostWindow {
            host_id: sn.host_id,
            binding: sn.binding,
            local_win_id: sn.local_win_id,
            parent_host_id: sn.parent_host_id,
            launch_id: sn.launch_id,
            kind: sn.kind,
            modal_scope: sn.modal_scope,
            has_frame: sn.has_frame,
            resizable: sn.resizable,
            min_size: (0, 0),
            grab_input: sn.grab_input,
            app_label: String::from(app_label),
            title: sn.title.clone(),
            app_id: sn.app_id.clone(),
            cached_display_title: String::new(),
            cached_display_title_arc: Arc::from(""),
            cached_title_src: String::new(),
            cached_app_id_src: String::new(),
            cached_local_win_id: 0,
            rect: WinRect {
                x: 64.0 + step * 38.0,
                y: 20.0 + step * 30.0,
                w: 0.0,
                h: 0.0,
            },
            saved_rect: None,
            maximized: false,
            fullscreen: false,
            pre_fullscreen_rect: None,
            pre_fullscreen_maximized: false,
            minimized,
            bitmap: None,
            bitmap_seq: 0,
            scene_seq: 0,
            frame_geom_w: fw,
            frame_geom_h: fh,
            last_sent_resize: (0, 0),
            told_place: None,
            window_state: None,
        };
        hw.set_min_size(sn.min_size, ctx.work_w, ctx.work_h);
        if is_overlay && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor) {
            let clamped = LogicalRect {
                x: px as i32 + anc.x,
                y: py as i32 + anc.y,
                w: fw.max(anc.w).max(1),
                h: fh.max(anc.h).max(1),
            }
            .clamp_to_work_area(ctx.work_rect);
            hw.rect = WinRect {
                x: clamped.x as f32,
                y: clamped.y as f32,
                w: clamped.w as f32,
                h: clamped.h as f32,
            };
        } else {
            hw.place(parent_rect, (fw, fh), ctx.work_w, ctx.work_h);
        }
        hw.refresh_display_title();
        st.windows.push(hw);
        st.layout_rev = st.layout_rev.wrapping_add(1);
        if !sn.is_behind {
            ctx.newly_mapped.push(sn.host_id);
        }
        ctx.changed = true;
    }

    if let Some(frame) = sn.front.as_ref()
        && let Some(hw) = st.windows.iter().find(|w| w.host_id == sn.host_id)
        && !hw.minimized
        && let again = hw
            .window_state
            .is_some_and(|state| ctx.ui.wants_picture(state))
        && (again || frame.commit_seq > hw.bitmap_seq)
        && let Some(cropped) = frame.crop_visible_geometry()
    {
        let same_size = hw.bitmap.is_some()
            && hw.frame_geom_w == frame.geom_w
            && hw.frame_geom_h == frame.geom_h;
        let can_fb = ctx.allow_fast_blit
            && !again
            && !ctx.changed
            && ctx.rec_binding != Some(sn.binding)
            && same_size
            && st.focused == Some(sn.host_id)
            && !is_overlay
            && !ctx.has_popover;
        ctx.frames_to_build.push(FrameToBuild {
            host_id: sn.host_id,
            commit_seq: frame.commit_seq,
            geom_w: frame.geom_w,
            geom_h: frame.geom_h,
            picture: cropped,
            bar: hw.bar() as u32,
            can_fb,
            // A person can have changed the size of the window since an older picture.
            chosen: frame.commit_seq > hw.bitmap_seq
                && sn.chosen_size == Some((frame.geom_w, frame.geom_h)),
        });
    }
}
