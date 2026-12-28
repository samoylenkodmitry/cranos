use super::*;
use crate::app_window::on_double_press;
use crate::desktop::{AppId, TITLE_BAR_H, WinRect};
use crate::sync::SpinMutex;
use crate::{cpu, ui::UiShared};
use alloc::rc::Rc;
use alloc::sync::Arc;
use core::cell::RefCell;
use core::sync::atomic::Ordering;
use cranos_runtime::focus_contract::{HostWindowId, WindowKind, put_windows_away};
use cranos_runtime::kernel_60hz_livewin_gpu_hotpath::resolve_v2_display_title_into;
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    assign_str_reuse, capture_focused_owner_chain_nodes_into, is_dock_eligible_node,
    resolve_v2_focus_after_sync_nodes, topmost_v2_window_nodes,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{FOCUS, RESIZE};
use cranos_runtime::window_protocol_v2::{
    DEFAULT_SESSION_BYTE_BUDGET, LogicalRect, PLACE, Placeholder, STATE_ACTIVATED, is_placeholder,
    place_event,
};
use cranos_shell::chrome::{
    Bar, FramedBody, LightActions, ResizeEdges, WindowSetup, WindowSurface,
};
use cranos_shell::controls::Action;
use cranos_shell::theme::palette;
use cranpose::prelude::*;
use cranpose_ui::{ImageBitmap, ImageSampling};

pub(super) fn reconcile_recovery_desktop_transition(s: &mut UiShared) -> bool {
    let cur_rev = crate::win_agent_host::recovery_ui_rev();
    let prev_rev = LAST_RECOVERY_UI_REV.load(Ordering::Relaxed);
    if cur_rev == prev_rev {
        return false;
    }
    LAST_RECOVERY_UI_REV.store(cur_rev, Ordering::Relaxed);
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    if let Some(rb) = rec_binding {
        let blurred_v2 = {
            let mut st = V2_HOST_WINDOWS.lock();
            let mut blurred = None;
            if let Some(foc) = st.focused
                && st
                    .windows
                    .iter()
                    .any(|w| w.host_id == foc && w.binding == rb)
            {
                if st.saved_recovery_focus.is_none() {
                    st.saved_recovery_focus = Some(foc);
                }
                st.focused = None;
                blurred = Some(foc);
            }
            if let Some(pr) = st.pending_raise
                && st
                    .windows
                    .iter()
                    .any(|w| w.host_id == pr && w.binding == rb)
            {
                st.pending_raise = None;
            }
            for hw in &mut st.windows {
                if hw.binding == rb {
                    hw.window_state = None;
                }
            }
            st.layout_rev = st.layout_rev.wrapping_add(1);
            blurred
        };
        if let Some(old_foc) = blurred_v2 {
            let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
        }
        {
            let mut slot = windows();
            if let Some(pos) = slot.items.iter().position(|w| w.channel.id == rb) {
                slot.items[pos].v2_keys.blur();
                let last = slot.items.len().saturating_sub(1);
                if pos != last {
                    slot.blur();
                    let mut target = slot.items.remove(pos);
                    target.drawn = 0;
                    slot.items.push(target);
                } else if let Some(w) = slot.items.last_mut() {
                    w.drawn = 0;
                }
                slot.menu = false;
            }
        }
        *DEDICATED_GUEST_WINDOW_STATE.lock() = None;
        PENDING_GUEST_RAISE.store(true, Ordering::Relaxed);
        s.desktop.close_popovers();
        s.desktop.open_or_focus(AppId::Guest);
        true
    } else {
        PENDING_GUEST_RAISE.store(false, Ordering::Relaxed);
        *DEDICATED_GUEST_WINDOW_STATE.lock() = None;
        let restored_foc = {
            let mut st = V2_HOST_WINDOWS.lock();
            let saved = st.saved_recovery_focus.take().or(st.focused);
            let next = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_v2_focus_after_sync_nodes(nodes, saved, &[], &[])
                    .or_else(|| topmost_v2_window_nodes(nodes))
            });
            st.focused = next;
            if let Some(nf) = next {
                if let Some(pos) = st.windows.iter().position(|w| w.host_id == nf) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                }
                st.pending_raise = Some(nf);
            }
            st.layout_rev = st.layout_rev.wrapping_add(1);
            next
        };
        if let Some(nf) = restored_foc {
            let _ = focus_v2_window(nf);
        }
        true
    }
}

pub(super) fn sync_v2_windows(
    s: &mut UiShared,
    hw_fb: &mut crate::fb::Framebuffer,
    ui: &mut crate::cranpose_host::CranposeHost,
    show_cursor: bool,
    allow_fast_blit: bool,
) -> bool {
    // Zero-allocation fast exit on desktop frames when no Wire ABI v2 windows or pending
    // v2 state/raise transitions exist anywhere.
    let any_session_v2 = windows()
        .items
        .iter()
        .any(|w| !w.v2.windows().is_empty() || !w.pending_v2_state.is_empty());
    if !any_session_v2 {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.is_empty()
            && st.away.is_empty()
            && st.pending_raise.is_none()
            && st.synced_layout_rev == st.layout_rev
        {
            return false;
        }
    }

    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = V2_SYNC_SCRATCH.lock().take();
    v2_windows_snapshot_into(&mut scratch.snaps, &mut scratch.ids);
    scratch.closed.clear();
    {
        let slot = windows();
        scratch
            .closed
            .extend(slot.items.iter().filter(|w| w.leaves).map(|w| w.channel.id));
    }
    // Resolve installed app labels before locking `V2_HOST_WINDOWS` to preserve lock ordering.
    for (i, sn) in scratch.snaps.iter().enumerate() {
        if let Some(lbl_slot) = scratch.snap_labels.get_mut(i) {
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, lbl_slot);
        } else {
            let mut lbl = String::with_capacity(24);
            resolve_v2_window_app_label_into(sn.binding, sn.launch_id, &sn.app_id, &mut lbl);
            scratch.snap_labels.push(lbl);
        }
    }
    scratch.snap_labels.truncate(scratch.snaps.len());
    let work_w = s.desktop.screen_w.max(640.0);
    let work_h = s.desktop.workspace_h().max(400.0);

    let work_rect = LogicalRect {
        x: 0,
        y: 0,
        w: work_w as u32,
        h: work_h as u32,
    };

    let mut changed = false;
    let mut newly_focused: Option<HostWindowId> = None;
    let mut focus_cleared = false;
    scratch.frames_to_build.clear();
    scratch.newly_mapped.clear();
    let focused_before;

    {
        let mut st = V2_HOST_WINDOWS.lock();
        if st.synced_layout_rev != st.layout_rev {
            st.synced_layout_rev = st.layout_rev;
            changed = true;
        }
        focused_before = st.focused;
        // Capture the focused owner chain BEFORE removing any unmapped windows so closing a
        // modal dialog (or a nested modal and its immediate owner together) restores focus to
        // the nearest surviving eligible owner without background modals stealing focus.
        fill_v2_focus_nodes_into(&st.windows, None, &mut scratch.focus_nodes);
        capture_focused_owner_chain_nodes_into(
            &scratch.focus_nodes,
            focused_before,
            &mut scratch.owner_chain,
        );

        let old_len = st.windows.len();
        let V2HostWindowsState { windows, away, .. } = &mut *st;
        let is_shown = |hw: &V2HostWindow| scratch.snaps.iter().any(|sn| sn.host_id == hw.host_id);
        let back = put_windows_away(windows, away, is_shown, |hw| {
            scratch.closed.contains(&hw.binding)
        });
        if st.windows.len() != old_len || back != 0 {
            changed = true;
        }

        for hw in st.windows.iter_mut().rev().take(back).rev() {
            hw.window_state = None;
            scratch.newly_mapped.push(hw.host_id);
        }
        for (sn, app_label) in scratch.snaps.iter().zip(scratch.snap_labels.iter()) {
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
                    || hw.app_label != *app_label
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
                    changed = true;
                }
                hw.resizable = sn.resizable;
                hw.set_min_size(sn.min_size, work_w, work_h);
                let grew = hw.grow_to_least();
                hw.grab_input = sn.grab_input;
                if is_overlay && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor) {
                    let clamped = LogicalRect {
                        x: px as i32 + anc.x,
                        y: py as i32 + anc.y,
                        w: sn.front.as_ref().map_or(anc.w, |f| f.geom_w).max(1),
                        h: sn.front.as_ref().map_or(anc.h, |f| f.geom_h).max(1),
                    }
                    .clamp_to_work_area(work_rect);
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
                        changed = true;
                    }
                }
                if grew {
                    st.layout_rev = st.layout_rev.wrapping_add(1);
                    changed = true;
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
                    app_label: app_label.clone(),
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
                hw.set_min_size(sn.min_size, work_w, work_h);
                if is_overlay && let (Some((px, py)), Some(anc)) = (parent_picture, sn.anchor) {
                    let clamped = LogicalRect {
                        x: px as i32 + anc.x,
                        y: py as i32 + anc.y,
                        w: fw.max(anc.w).max(1),
                        h: fh.max(anc.h).max(1),
                    }
                    .clamp_to_work_area(work_rect);
                    hw.rect = WinRect {
                        x: clamped.x as f32,
                        y: clamped.y as f32,
                        w: clamped.w as f32,
                        h: clamped.h as f32,
                    };
                } else {
                    hw.place(parent_rect, (fw, fh), work_w, work_h);
                }
                hw.refresh_display_title();
                st.windows.push(hw);
                st.layout_rev = st.layout_rev.wrapping_add(1);
                if !sn.is_behind {
                    scratch.newly_mapped.push(sn.host_id);
                }
                changed = true;
            }

            if let Some(frame) = sn.front.as_ref()
                && let Some(hw) = st.windows.iter().find(|w| w.host_id == sn.host_id)
                && !hw.minimized
                && let again = hw.window_state.is_some_and(|state| ui.wants_picture(state))
                && (again || frame.commit_seq > hw.bitmap_seq)
                && let Some(cropped) = frame.crop_visible_geometry()
            {
                let same_size = hw.bitmap.is_some()
                    && hw.frame_geom_w == frame.geom_w
                    && hw.frame_geom_h == frame.geom_h;
                let can_fb = allow_fast_blit
                    && !again
                    && !changed
                    && rec_binding != Some(sn.binding)
                    && same_size
                    && st.focused == Some(sn.host_id)
                    && !is_overlay
                    && !s.desktop.has_popover()
                    && !s.desktop.has_banner();
                scratch.frames_to_build.push(FrameToBuild {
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

        fill_v2_focus_nodes_into(&st.windows, rec_binding, &mut scratch.focus_nodes);
        let next_focused = resolve_v2_focus_after_sync_nodes(
            &scratch.focus_nodes,
            focused_before,
            &scratch.owner_chain,
            &scratch.newly_mapped,
        );
        if next_focused != focused_before {
            st.focused = next_focused;
            if let Some(nf) = next_focused {
                if let Some(pos) = st.windows.iter().position(|w| w.host_id == nf) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                }
                st.pending_raise = Some(nf);
                newly_focused = Some(nf);
            } else {
                st.pending_raise = None;
                focus_cleared = true;
            }
            changed = true;
        }
        st.synced_layout_rev = st.layout_rev;
    }

    if let Some(new_foc) = newly_focused {
        if let Some(old_foc) = focused_before
            && old_foc != new_foc
        {
            let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
        }
        let _ = focus_v2_window(new_foc);
    } else if focus_cleared && let Some(old_foc) = focused_before {
        let _ = push_v2_event_by_host_id(old_foc, FOCUS, 0, 0, 0);
    }

    changed |= apply_v2_state_requests(s);
    if let Some((_, ws)) = take_v2_pending_raise() {
        let _ = ui.raise_window_by_state(ws);
        changed = true;
    }

    for FrameToBuild {
        host_id: hid,
        commit_seq: seq,
        geom_w: gw,
        geom_h: gh,
        picture,
        bar,
        can_fb,
        chosen,
    } in scratch.frames_to_build.drain(..)
    {
        if can_fb
            && let Some(ws) = v2_window_state(hid)
            && ui.fast_blit_window_body_by_state(
                ws,
                bar,
                picture.width,
                picture.height,
                &picture.pixels,
                hw_fb,
                show_cursor,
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
                ui.use_scene(state);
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
                        hw.place(owner, (gw, gh), work_w, work_h);
                    } else {
                        hw.fit((gw, gh), work_w, work_h);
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
    V2_SYNC_SCRATCH.lock().put(scratch);
    tell_v2_places((work_w as u32, work_h as u32));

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

pub(super) struct V2FrameSnapshot {
    pub(super) host_id: HostWindowId,
    pub(super) is_overlay: bool,
    pub(super) is_dock_eligible: bool,
    pub(super) resizable: bool,
    pub(super) maximized: bool,
    pub(super) fullscreen: bool,
    pub(super) has_bar: bool,
    pub(super) pos_x: f32,
    pub(super) pos_y: f32,
    pub(super) rect_w: f32,
    pub(super) rect_h: f32,
    pub(super) least_w: f32,
    pub(super) least_h: f32,
    pub(super) display_title: Arc<str>,
    pub(super) bitmap: Option<ImageBitmap>,
}

pub(super) static V2_VISIBLE_SCRATCH: SpinMutex<Vec<V2FrameSnapshot>> = SpinMutex::new(Vec::new());

/// Renders every mapped Wire ABI v2 guest window as an independent CranOS floating/CSD/popup window.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn V2Windows(revision: u64, shared: Rc<RefCell<UiShared>>) {
    let _ = revision;
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let (mut wins, focused_id, layout_rev) = {
        let st = V2_HOST_WINDOWS.lock();
        if st.windows.iter().all(|w| w.is_hidden(rec_binding)) {
            return;
        }
        let mut wins = core::mem::take(&mut *V2_VISIBLE_SCRATCH.lock());
        wins.clear();
        wins.reserve(st.windows.len());
        for w in &st.windows {
            if !w.is_hidden(rec_binding) {
                let (pos_x, pos_y) = w.screen_pos();
                let (least_w, least_h) = w.least();
                let display_title = if !w.cached_display_title_arc.is_empty() {
                    Arc::clone(&w.cached_display_title_arc)
                } else if !w.cached_display_title.is_empty() {
                    Arc::from(w.cached_display_title.as_str())
                } else {
                    let mut dt = String::new();
                    resolve_v2_display_title_into(&w.title, &w.app_id, w.local_win_id, &mut dt);
                    Arc::from(dt.as_str())
                };
                wins.push(V2FrameSnapshot {
                    host_id: w.host_id,
                    is_overlay: w.is_overlay(),
                    is_dock_eligible: is_dock_eligible_node(&w.focus_node(None)),
                    resizable: w.resizable,
                    maximized: w.maximized,
                    fullscreen: w.fullscreen,
                    has_bar: w.bar() > 0.0,
                    pos_x,
                    pos_y,
                    rect_w: w.rect.w,
                    rect_h: w.rect.h,
                    least_w,
                    least_h,
                    display_title,
                    bitmap: w.bitmap.clone(),
                });
            }
        }
        (wins, st.focused, st.layout_rev)
    };
    for win in wins.drain(..) {
        let hid = win.host_id;
        let is_foc = focused_id == Some(hid);
        let sh = Rc::clone(&shared);
        key(hid.0, move || {
            V2GuestWindowFrame(win, is_foc, layout_rev, sh);
        });
    }
    if wins.capacity() <= 64 {
        let mut scratch = V2_VISIBLE_SCRATCH.lock();
        if scratch.capacity() < wins.capacity() {
            *scratch = wins;
        }
    }
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub(super) fn V2GuestWindowFrame(
    win: V2FrameSnapshot,
    focused: bool,
    layout_rev: u64,
    shared: Rc<RefCell<UiShared>>,
) {
    let hid = win.host_id;
    let is_overlay = win.is_overlay;
    let win_state = rememberWindowStateAt(win.pos_x, win.pos_y, win.rect_w, win.rect_h);
    bind_v2_window_state(hid, win_state);
    let applied_rev = cranpose::rememberMutableStateOf(|| layout_rev);
    if applied_rev.get_non_reactive() != layout_rev {
        applied_rev.set(layout_rev);
        win_state.set_position(Some(Point::new(win.pos_x, win.pos_y)));
        win_state.set_size(Size::new(win.rect_w, win.rect_h));
    }

    let maximized = win.maximized;
    let fullscreen = win.fullscreen;
    let can_resize = !is_overlay && win.resizable && !maximized && !fullscreen;
    let least = (win.least_w, win.least_h);
    let sh_res = Rc::clone(&shared);
    let setup = WindowSetup::new(move |config| {
        let sh_res = Rc::clone(&sh_res);
        let config = config
            // The shadow that a program draws around its menu is outside of the picture.
            .with_shadow(!maximized && !fullscreen)
            .with_resizable(can_resize)
            .with_min_size(least.0, least.1)
            .on_moved(move |sx, sy| {
                sync_v2_window_moved(hid, sx, sy);
            })
            .on_resized(move |w, h| {
                if sync_v2_window_resized(hid, w, h) {
                    sh_res.borrow_mut().notify();
                }
            })
            .on_close_requested(move || {
                close_v2_window(hid);
            });
        if is_overlay {
            // A menu can have clear corners.
            config
                .with_transparent(true)
                .with_level(WindowLevel::AlwaysOnTop)
        } else {
            config
        }
    });

    let need_bar = !is_overlay && !fullscreen && win.has_bar;
    let bar = need_bar.then(|| {
        let sh_max = Rc::clone(&shared);
        let zoom = Action::new(move || {
            let (w, h) = {
                let s = sh_max.borrow();
                (s.desktop.workspace_w(), s.desktop.workspace_h())
            };
            toggle_v2_window_maximize(hid, w, h);
            sh_max.borrow_mut().notify();
        });
        let active = shared.borrow().desktop.shows_active(win_state, focused);
        let sh_min = Rc::clone(&shared);
        let minimize = win.is_dock_eligible.then(|| {
            Action::new(move || {
                minimize_v2_windows(Some(hid));
                sh_min.borrow_mut().notify();
            })
        });
        let mut drag = Modifier::empty();
        if !maximized {
            drag = drag.window_drag_area(|| {}, || {});
        }
        let zoom_opt = win.resizable.then(|| zoom.clone());
        let sh_close = Rc::clone(&shared);
        Bar {
            title: String::from(win.display_title.as_ref()),
            detail: String::new(),
            active,
            maximized,
            actions: LightActions {
                close: Some(Action::new(move || {
                    close_v2_window(hid);
                    sh_close.borrow_mut().notify();
                })),
                minimize,
                zoom: zoom_opt,
            },
            drag: on_double_press(drag, hid.0, Rc::new(move || zoom.run())),
            inset: 80.0,
        }
    });
    let bitmap = win.bitmap;
    let body = Action::new(move || {
        if is_overlay || fullscreen {
            GuestPicture(hid, bitmap.clone());
            return;
        }
        let bitmap = bitmap.clone();
        FramedBody(
            TITLE_BAR_H,
            bar.clone(),
            palette().content,
            Modifier::empty(),
            || {},
            move || GuestPicture(hid, bitmap.clone()),
        );
        if can_resize {
            ResizeEdges(win_state);
        }
    });
    WindowSurface(
        String::from(win.display_title.as_ref()),
        win_state,
        setup,
        body,
    );
}

pub(super) fn picture_place(size: Size, pixels: (u32, u32)) -> (Rect, ImageSampling) {
    let scale = crate::fb::scale_120() as f32 / 120.0;
    let fits = |points: f32, pixels: u32| libm::fabsf(points * scale - pixels as f32) < 1.0;
    if fits(size.width, pixels.0) && fits(size.height, pixels.1) {
        let size = Size::new(pixels.0 as f32 / scale, pixels.1 as f32 / scale);
        return (Rect::from_size(size), ImageSampling::Nearest);
    }
    (Rect::from_size(size), ImageSampling::Linear)
}

pub(super) fn picture_budget(scale_120: u64) -> usize {
    DEFAULT_SESSION_BYTE_BUDGET * (scale_120 * scale_120) as usize / (120 * 120)
}

#[allow(non_snake_case)]
#[composable(no_skip)]
pub(super) fn GuestPicture(hid: HostWindowId, bitmap: Option<ImageBitmap>) {
    Box(
        Modifier::empty()
            .test_tag("guest:view")
            .fill_max_size()
            .draw_behind(move |scope| {
                if let Some(ref img) = bitmap {
                    let (rect, sampling) = picture_place(scope.size(), (img.width(), img.height()));
                    scope.draw_image_at_sampled(rect, img.clone(), 1.0, None, sampling);
                }
            })
            .pointer_input(hid.0, move |scope| async move {
                scope
                    .await_pointer_event_scope(|events| async move {
                        loop {
                            let ev = events.await_pointer_event().await;
                            pointer_v2(hid, ev.kind, ev.position, ev.scroll_delta);
                        }
                    })
                    .await;
            }),
        BoxSpec::default(),
        || {},
    );
}
