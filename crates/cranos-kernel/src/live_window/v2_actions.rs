use super::*;
use crate::desktop::{MIN_WIN_H, MIN_WIN_W, TOP_BAR_H, WinRect};
use crate::sync::SpinMutex;
use cranos_runtime::focus_contract::{
    GrabDismissOutcome, HostWindowId, ModalScope, PointerButtonCode, TargetedButtonAction,
    V2WindowEntry, WindowKind, build_v2_dock_tasks, decide_targeted_window_button,
};
use cranos_runtime::guest_keyboard::{Event, GuestKey, GuestKeyboard};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    assign_str_reuse, is_last_window_nodes, resolve_blocking_modal_nodes,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{BUTTON, Binding, FOCUS, MOTION, RESIZE, WHEEL};
use cranos_runtime::vr_livewin_gpucomp_hotpath::{
    V2DockTaskJsonView, V2ModalScopeView, V2WindowJsonView, write_v2_dock_task_json_into,
    write_v2_window_json_into,
};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, POINTER_LEAVE, STATE_ACTIVATED, STATE_FULLSCREEN, STATE_MAXIMIZED,
};
use cranpose::prelude::*;

pub(super) struct V2JsonMeta {
    pub(super) host_id: HostWindowId,
    pub(super) local_win_id: u32,
    pub(super) parent_host_id: Option<HostWindowId>,
    pub(super) modal_scope: ModalScope,
    pub(super) launch_id: u32,
    pub(super) binding: Binding,
    pub(super) app_id: String,
    pub(super) kind: WindowKind,
    pub(super) has_frame: bool,
    pub(super) minimized: bool,
    pub(super) rect: WinRect,
}

pub(super) struct V2DesktopJsonScratch {
    pub(super) entries: Vec<V2WindowEntry>,
    pub(super) meta: Vec<V2JsonMeta>,
    pub(super) resolved_label: String,
}

impl V2DesktopJsonScratch {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            meta: Vec::new(),
            resolved_label: String::new(),
        }
    }
}

pub(super) static V2_DESKTOP_JSON_SCRATCH: SpinMutex<V2DesktopJsonScratch> =
    SpinMutex::new(V2DesktopJsonScratch::new());

/// Read-only snapshot of mapped Wire ABI v2 windows and Dock tasks for `/desktop`
/// (`focused_window_id`, `managed_windows`, and `dock_tasks`), keeping legacy `/desktop`
/// `focused`/`windows` fields unchanged.
pub fn v2_desktop_state_json() -> (Option<u64>, Vec<String>, Vec<String>) {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let mut scratch = core::mem::replace(
        &mut *V2_DESKTOP_JSON_SCRATCH.lock(),
        V2DesktopJsonScratch::new(),
    );
    let (focused_id, dock_tasks) = {
        let st = V2_HOST_WINDOWS.lock();
        let entry_len = st.windows.len();
        fill_v2_window_entries_into(&st.windows, &mut scratch.entries);
        for (i, w) in st.windows.iter().enumerate() {
            if let Some(slot) = scratch.meta.get_mut(i) {
                slot.host_id = w.host_id;
                slot.local_win_id = w.local_win_id;
                slot.parent_host_id = w.parent_host_id;
                slot.modal_scope = w.modal_scope;
                slot.launch_id = w.launch_id;
                slot.binding = w.binding;
                assign_str_reuse(&mut slot.app_id, &w.app_id);
                slot.kind = w.kind;
                slot.has_frame = w.has_frame;
                slot.minimized = w.minimized;
                slot.rect = w.rect;
            } else {
                scratch.meta.push(V2JsonMeta {
                    host_id: w.host_id,
                    local_win_id: w.local_win_id,
                    parent_host_id: w.parent_host_id,
                    modal_scope: w.modal_scope,
                    launch_id: w.launch_id,
                    binding: w.binding,
                    app_id: w.app_id.clone(),
                    kind: w.kind,
                    has_frame: w.has_frame,
                    minimized: w.minimized,
                    rect: w.rect,
                });
            }
        }
        scratch.meta.truncate(entry_len);
        let visible_focused = st.focused.filter(|&hid| {
            st.windows
                .iter()
                .any(|w| w.host_id == hid && rec_binding != Some(w.binding))
        });
        let tasks = build_v2_dock_tasks(&scratch.entries, visible_focused, 9);
        (visible_focused.map(|id| id.0), tasks)
    };
    let mut rows = Vec::with_capacity(scratch.meta.len());
    for (w, entry) in scratch.meta.iter().zip(scratch.entries.iter()) {
        let kind = match w.kind {
            WindowKind::Normal => "normal",
            WindowKind::Dialog => "dialog",
            WindowKind::Popup => "popup",
            WindowKind::Tooltip => "tooltip",
        };
        let modal_scope = match w.modal_scope {
            ModalScope::None => V2ModalScopeView::None,
            ModalScope::Window(owner) => V2ModalScopeView::Window(owner.0),
            ModalScope::Run(run) => V2ModalScopeView::Run(run.0),
        };
        let app_label = if !entry.app_label.is_empty() {
            entry.app_label.as_str()
        } else {
            resolve_v2_window_app_label_into(
                w.binding,
                w.launch_id,
                &w.app_id,
                &mut scratch.resolved_label,
            );
            scratch.resolved_label.as_str()
        };
        let mut row = String::with_capacity(288);
        write_v2_window_json_into(
            &mut row,
            &V2WindowJsonView {
                host_id: w.host_id.0,
                local_win_id: w.local_win_id,
                parent_host_id: w.parent_host_id.map(|id| id.0),
                modal_scope,
                launch_id: w.launch_id,
                session_surface: w.binding.surface,
                app_id: &w.app_id,
                app_label,
                title: &entry.title,
                kind,
                has_frame: w.has_frame,
                focused: focused_id == Some(w.host_id.0),
                hidden_by_recovery: rec_binding == Some(w.binding),
                minimized: w.minimized,
                x: w.rect.x as i32,
                y: w.rect.y as i32,
                w: w.rect.w as i32,
                h: w.rect.h as i32,
            },
        );
        rows.push(row);
    }
    let mut dock_rows = Vec::with_capacity(dock_tasks.len());
    for t in &dock_tasks {
        let mut row = String::with_capacity(192);
        write_v2_dock_task_json_into(
            &mut row,
            &V2DockTaskJsonView {
                host_id: t.host_id.0,
                effective_target_id: t.effective_target_id.0,
                app_label: &t.app_label,
                title: &t.title,
                dock_badge: &t.dock_badge,
                dock_label: &t.dock_label,
                focused: t.focused,
                blocked_by_modal: t.blocked_by_modal,
            },
        );
        dock_rows.push(row);
    }
    if scratch.meta.capacity() <= 64 {
        let mut slot = V2_DESKTOP_JSON_SCRATCH.lock();
        if slot.meta.capacity() <= scratch.meta.capacity() {
            *slot = scratch;
        }
    }
    (focused_id, rows, dock_rows)
}

/// Records updated floating coordinates of a v2 window without triggering full recomposition.
pub fn sync_v2_window_moved(host_id: HostWindowId, sx: f32, sy: f32) {
    let mut st = V2_HOST_WINDOWS.lock();
    if let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) {
        if w.fullscreen {
            return;
        }
        w.rect.x = sx;
        w.rect.y = (sy - TOP_BAR_H).max(0.0);
    }
}

/// Updates floating size of a v2 window and delivers targeted `POLL_V2(RESIZE)` to that window only.
pub fn sync_v2_window_resized(host_id: HostWindowId, w_px: f32, h_px: f32) -> bool {
    let target_body = {
        let mut st = V2_HOST_WINDOWS.lock();
        let is_focused = st.focused == Some(host_id);
        let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
            return false;
        };
        if w.fullscreen {
            return false;
        }
        let least = w.least();
        w.rect.w = w_px.max(least.0);
        w.rect.h = h_px.max(least.1);
        let (bw, bh) = w.body();
        // A window without a picture has only a guessed size.
        if w.bitmap.is_none() || w.last_sent_resize == (bw, bh) {
            return false;
        }
        w.last_sent_resize = (bw, bh);
        (bw, bh, v2_state_flags(w, is_focused))
    };
    push_v2_event_by_host_id(host_id, RESIZE, target_body.0, target_body.1, target_body.2);
    true
}

pub(super) fn v2_state_flags(w: &V2HostWindow, focused: bool) -> u64 {
    (if focused { STATE_ACTIVATED } else { 0 })
        | (if w.maximized { STATE_MAXIMIZED } else { 0 })
        | (if w.fullscreen { STATE_FULLSCREEN } else { 0 })
}

pub(super) fn restore_window_from_fullscreen(w: &mut V2HostWindow) {
    w.fullscreen = false;
    w.maximized = w.pre_fullscreen_maximized;
    w.pre_fullscreen_maximized = false;
    if let Some(prev) = w.pre_fullscreen_rect.take() {
        w.rect = prev;
        w.grow_to_least();
    }
}

/// Returns `true` while any visible, non-minimized v2 guest window is in full screen.
pub fn has_fullscreen_v2_window() -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.fullscreen && !w.is_hidden(rec_binding))
}

/// Returns `true` when the currently focused visible v2 guest window is in full screen.
pub fn has_focused_fullscreen_v2_window() -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    let st = V2_HOST_WINDOWS.lock();
    let Some(foc) = st.focused else {
        return false;
    };
    st.windows
        .iter()
        .any(|w| w.host_id == foc && w.fullscreen && !w.is_hidden(rec_binding))
}

/// Returns `true` if `host_id` is currently a visible full-screen v2 window.
pub fn is_v2_window_fullscreen(host_id: HostWindowId) -> bool {
    let rec_binding = crate::win_agent_host::recovery_desktop_binding();
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.host_id == host_id && w.fullscreen && !w.is_hidden(rec_binding))
}

/// Exits full screen on `host_id` (e.g. when the user presses Escape), restoring its previous bounds.
pub fn exit_v2_fullscreen(host_id: HostWindowId) -> bool {
    set_v2_window_fullscreen(host_id, false, 0.0, 0.0)
}

/// Enters or exits full screen on a single normal v2 window over the menu bar and dock.
pub fn set_v2_window_fullscreen(
    host_id: HostWindowId,
    on: bool,
    screen_w: f32,
    screen_h: f32,
) -> bool {
    let mut resizes: SmallCopyBatch<(HostWindowId, u32, u32, u64), 16> = SmallCopyBatch::new();
    let mut focus_change: Option<(Option<HostWindowId>, HostWindowId)> = None;
    {
        let mut st = V2_HOST_WINDOWS.lock();
        let Some(pos) = st.windows.iter().position(|w| w.host_id == host_id) else {
            return false;
        };
        if on {
            if st.windows[pos].kind != WindowKind::Normal || st.windows[pos].minimized {
                return false;
            }
            let blocked = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, host_id) != host_id
            });
            if blocked {
                return false;
            }
            // Keep at most one v2 window in full screen at a time.
            for w in &mut st.windows {
                if w.host_id != host_id && w.fullscreen {
                    restore_window_from_fullscreen(w);
                    let (bw, bh) = w.body();
                    w.last_sent_resize = (bw, bh);
                    resizes.push((w.host_id, bw, bh, v2_state_flags(w, false)));
                }
            }
            let prev_focused = st.focused;
            let mut target = st.windows.remove(pos);
            if !target.fullscreen {
                target.pre_fullscreen_rect = Some(target.rect);
                target.pre_fullscreen_maximized = target.maximized;
                target.fullscreen = true;
                target.maximized = false;
            }
            target.rect = WinRect {
                x: 0.0,
                y: 0.0,
                w: screen_w.max(MIN_WIN_W),
                h: screen_h.max(MIN_WIN_H),
            };
            let (bw, bh) = target.body();
            target.last_sent_resize = (bw, bh);
            let flags = v2_state_flags(&target, true);
            st.windows.push(target);
            st.focused = Some(host_id);
            st.pending_raise = Some(host_id);
            st.layout_rev = st.layout_rev.wrapping_add(1);
            if prev_focused != Some(host_id) {
                focus_change = Some((prev_focused, host_id));
            }
            resizes.push((host_id, bw, bh, flags));
        } else {
            if !st.windows[pos].fullscreen {
                return false;
            }
            let is_focused = st.focused == Some(host_id);
            let w = &mut st.windows[pos];
            restore_window_from_fullscreen(w);
            let (bw, bh) = w.body();
            w.last_sent_resize = (bw, bh);
            resizes.push((host_id, bw, bh, v2_state_flags(w, is_focused)));
            st.layout_rev = st.layout_rev.wrapping_add(1);
        }
    }
    if let Some((prev_foc, new_foc)) = focus_change {
        if let Some(old_id) = prev_foc
            && old_id != new_foc
        {
            let _ = push_v2_event_by_host_id(old_id, FOCUS, 0, 0, 0);
        }
        let _ = focus_v2_window(new_foc);
    }
    resizes.for_each(|(hid, bw, bh, flags)| {
        let _ = push_v2_event_by_host_id(hid, RESIZE, bw, bh, flags);
    });
    true
}

/// A person closes this window. The last ordinary window of a program closes the program, and CranOS
/// keeps its memory. All other windows get a request to close.
pub fn close_v2_window(host_id: HostWindowId) {
    match closes_program(host_id) {
        Some(id) => close_and_show_next(id.surface, close),
        None => request_v2_window_close(host_id),
    }
}

/// The guest that closes together with this window. CranOS can keep its memory now.
pub fn closes_program(host_id: HostWindowId) -> Option<Binding> {
    let id = {
        let st = V2_HOST_WINDOWS.lock();
        let own = st.windows.iter().find(|w| w.host_id == host_id)?.binding;
        with_v2_focus_nodes(&st.windows, None, |nodes| {
            is_last_window_nodes(nodes, host_id)
        })
        .then_some(own)?
    };
    crate::home_mark::can_keep(id.surface).then_some(id)
}

/// CranOS can keep the memory of the program with this window now.
pub fn can_keep_program(host_id: HostWindowId) -> bool {
    let id = V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .find(|w| w.host_id == host_id)
        .map(|w| w.binding);
    id.is_some_and(|id| crate::home_mark::can_keep(id.surface))
}

/// Sends a graceful `POLL_V2(CLOSE_REQUEST)` targeting only `host_id` (never sibling windows).
pub fn request_v2_window_close(host_id: HostWindowId) {
    let _ = push_v2_event_by_host_id(host_id, CLOSE_REQUEST, 0, 0, 0);
}

/// False for a window with a fixed size.
pub fn can_zoom(host_id: HostWindowId) -> bool {
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| w.host_id == host_id && w.resizable)
}

/// Toggles maximized state of a single v2 window and sends targeted `POLL_V2(RESIZE)`.
pub fn toggle_v2_window_maximize(host_id: HostWindowId, work_w: f32, work_h: f32) {
    let resize_req = {
        let mut st = V2_HOST_WINDOWS.lock();
        // A program may ask for this while another window has the focus.
        let is_focused = st.focused == Some(host_id);
        let res = {
            let Some(w) = st.windows.iter_mut().find(|w| w.host_id == host_id) else {
                return;
            };
            if w.fullscreen {
                restore_window_from_fullscreen(w);
            }
            if w.maximized {
                w.maximized = false;
                if let Some(prev) = w.saved_rect.take() {
                    w.rect = prev;
                    w.grow_to_least();
                }
            } else if !w.resizable {
                return;
            } else {
                w.saved_rect = Some(w.rect);
                w.maximized = true;
                w.rect = WinRect {
                    x: 0.0,
                    y: 0.0,
                    w: work_w.max(MIN_WIN_W),
                    h: work_h.max(MIN_WIN_H),
                };
            }
            let (bw, bh) = w.body();
            w.last_sent_resize = (bw, bh);
            (bw, bh, v2_state_flags(w, is_focused))
        };
        st.layout_rev = st.layout_rev.wrapping_add(1);
        res
    };
    let _ = push_v2_event_by_host_id(host_id, RESIZE, resize_req.0, resize_req.1, resize_req.2);
}

/// Dismisses any grabbing v2 popups (children first) and immediately clears their grab state
/// so the subsequent click reaches underlying windows cleanly.
pub fn dismiss_grabbing_v2_popups(except_host_id: Option<HostWindowId>) -> bool {
    let to_dismiss = {
        let mut st = V2_HOST_WINDOWS.lock();
        let mut ids: SmallCopyBatch<HostWindowId, 16> = SmallCopyBatch::new();
        for w in st.windows.iter_mut().rev() {
            if matches!(w.kind, WindowKind::Popup)
                && w.grab_input
                && Some(w.host_id) != except_host_id
            {
                w.grab_input = false;
                ids.push(w.host_id);
            }
        }
        ids
    };
    let dismissed = !to_dismiss.is_empty();
    to_dismiss.for_each(|hid| {
        let _ = push_v2_event_by_host_id(hid, CLOSE_REQUEST, 0, 0, 0);
    });
    dismissed
}

/// Host-level pre-dispatch filter for physical/synthetic pointer button events.
/// When a grabbing v2 popup is active and the user clicks outside it, this dismisses all
/// grabbing popups and consumes BOTH the press AND its matching release before ANY underlying
/// native Cranpose window or v2 guest window receives the click.
pub fn intercept_grabbing_popup_mouse_button(button: u8, pressed: bool, lx: f32, ly: f32) -> bool {
    let (has_grab, inside_grab) = {
        let st = V2_HOST_WINDOWS.lock();
        let mut any = false;
        let mut inside = false;
        for w in &st.windows {
            if matches!(w.kind, WindowKind::Popup) && w.grab_input {
                any = true;
                let sx = w.rect.x;
                let sy = TOP_BAR_H + w.rect.y;
                if lx >= sx && lx < sx + w.rect.w && ly >= sy && ly < sy + w.rect.h {
                    inside = true;
                }
            }
        }
        (any, inside)
    };
    let outcome =
        GRAB_DISMISS_GATE
            .lock()
            .on_button(button.min(15), pressed, has_grab, inside_grab);
    match outcome {
        GrabDismissOutcome::Dispatch => false,
        GrabDismissOutcome::DismissAndConsumePress => {
            let _ = dismiss_grabbing_v2_popups(None);
            true
        }
        GrabDismissOutcome::ConsumeRelease => true,
    }
}

/// Returns `true` when any v2 popup currently holds an active pointer grab.
pub fn has_grabbing_v2_popup() -> bool {
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input)
}

pub(super) fn map_v2_targeted_coords(
    host_id: HostWindowId,
    local_x: i32,
    local_y: i32,
) -> Option<(u32, u32)> {
    let st = V2_HOST_WINDOWS.lock();
    // A headset can still point at a window that went to the dock.
    let w = st
        .windows
        .iter()
        .find(|w| w.host_id == host_id && !w.minimized)?;
    let (vw, vh) = (w.rect.w.max(1.0), w.rect.h.max(1.0));
    let fw = w.frame_geom_w.max(1);
    let fh = w.frame_geom_h.max(1);
    let x = ((local_x.max(0) as f32 * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((local_y.max(0) as f32 * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    Some((x, y))
}

/// Delivers targeted motion coordinates to v2 window `host_id` (used by CranVR lifted panels).
pub fn pointer_v2_targeted_motion(host_id: HostWindowId, local_x: i32, local_y: i32) {
    if let Some((x, y)) = map_v2_targeted_coords(host_id, local_x, local_y) {
        let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    }
}

/// Delivers a targeted pointer button edge to v2 window `host_id`, enforcing the exact same
/// grabbing-popup dismissal and modal-redirection contract as host-level `pointer_v2`.
/// Returns `true` when the button edge was delivered to `host_id`.
pub fn pointer_v2_targeted_button(host_id: HostWindowId, button: u8, pressed: bool) -> bool {
    let (has_grab, target_is_grab, hidden, blocking_modal) = {
        let st = V2_HOST_WINDOWS.lock();
        let any = st
            .windows
            .iter()
            .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let inside = st
            .windows
            .iter()
            .any(|w| w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
            resolve_blocking_modal_nodes(nodes, host_id)
        });
        let modal = (eff != host_id).then_some(eff);
        let hidden = st
            .windows
            .iter()
            .any(|w| w.host_id == host_id && w.minimized);
        (any, inside, hidden, modal)
    };
    match decide_targeted_window_button(
        &mut GRAB_DISMISS_GATE_VR_TARGETED.lock(),
        host_id,
        button.min(15),
        pressed,
        has_grab,
        target_is_grab,
        hidden,
        blocking_modal,
    ) {
        TargetedButtonAction::DismissGrabbingPopups => {
            let _ = dismiss_grabbing_v2_popups(Some(host_id));
            false
        }
        TargetedButtonAction::ConsumeRelease | TargetedButtonAction::Ignore => false,
        TargetedButtonAction::FocusModal(modal_child) => {
            V2_HOST_WINDOWS.lock().pending_raise = Some(modal_child);
            set_v2_focus(Some(modal_child));
            false
        }
        TargetedButtonAction::DeliverButton {
            host_id,
            linux_code,
            pressed,
            focus_target,
        } => {
            if focus_target {
                set_v2_focus(Some(host_id));
            }
            let _ = push_v2_event_by_host_id(host_id, BUTTON, linux_code, u32::from(pressed), 0);
            true
        }
    }
}

/// Delivers targeted vertical scroll wheel notches to v2 window `host_id`.
pub fn pointer_v2_targeted_wheel(host_id: HostWindowId, scroll_delta: i8) {
    if scroll_delta == 0 || map_v2_targeted_coords(host_id, 0, 0).is_none() {
        return;
    }
    let code = if scroll_delta > 0 { 4 } else { 5 };
    let count = u32::from(scroll_delta.unsigned_abs()).clamp(1, 32);
    let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count, 0);
}

/// Updates v2 shell focus to `next` (or blurs previous v2 focus when `next` is `None`),
/// always redirecting through any active blocking modal chain. A window in the dock never takes
/// the focus. [`activate_v2_dock_task`] brings it back first.
pub fn set_v2_focus(next: Option<HostWindowId>) {
    let (prev, effective_next) = {
        let mut st = V2_HOST_WINDOWS.lock();
        let resolved = next.and_then(|hid| {
            if !st.windows.iter().any(|w| w.host_id == hid) {
                return None;
            }
            Some(with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, hid)
            }))
        });
        if st
            .windows
            .iter()
            .any(|w| resolved == Some(w.host_id) && w.minimized)
        {
            return;
        }
        if st.focused == resolved {
            if let (Some(req), Some(eff)) = (next, resolved)
                && eff != req
            {
                st.pending_raise = Some(eff);
            }
            return;
        }
        let old = st.focused;
        if let Some(hid) = resolved {
            if let Some(pos) = st.windows.iter().position(|w| w.host_id == hid) {
                if !matches!(st.windows[pos].kind, WindowKind::Tooltip) {
                    let w = st.windows.remove(pos);
                    st.windows.push(w);
                    st.focused = Some(hid);
                    if next != Some(hid) {
                        st.pending_raise = Some(hid);
                    }
                } else {
                    return;
                }
            } else {
                st.focused = None;
            }
        } else {
            st.focused = None;
        }
        let touched_fs = st
            .windows
            .iter()
            .any(|w| w.fullscreen && (Some(w.host_id) == old || Some(w.host_id) == st.focused));
        if touched_fs {
            st.layout_rev = st.layout_rev.wrapping_add(1);
        }
        (old, st.focused)
    };
    if let Some(old_id) = prev
        && Some(old_id) != effective_next
    {
        let _ = push_v2_event_by_host_id(old_id, FOCUS, 0, 0, 0);
    }
    if let Some(new_id) = effective_next {
        let _ = focus_v2_window(new_id);
    }
}

/// Sends the release of a key to a specific v2 [`HostWindowId`]. The number is from [`GuestKey::id`].
pub fn release_v2_key(host_id: HostWindowId, key: u32) -> bool {
    v2_key(host_id, false, |keys| keys.release(key))
}

/// Routes the press of a key directly to v2 window `host_id`.
pub fn press_v2_key(host_id: HostWindowId, key: &GuestKey) -> bool {
    v2_key(host_id, true, |keys| keys.press(key))
}

pub(super) fn v2_key(
    host_id: HostWindowId,
    pressed: bool,
    change: impl FnOnce(&mut GuestKeyboard) -> Vec<Event>,
) -> bool {
    let mut slot = windows();
    let Some(w) = slot
        .items
        .iter_mut()
        .find(|w| w.v2.by_host_id(host_id).is_some())
    else {
        return false;
    };
    if pressed {
        w.note_person(Some(host_id));
    }
    let events = change(&mut w.v2_keys);
    let wake = !events.is_empty();
    w.push_v2_keys(host_id, events);
    drop(slot);
    if wake {
        wake_guests();
    }
    true
}

/// Tells the guest about a change of Shift, Ctrl or Alt, see [`GuestKeyboard::hold`]. During a `drag` the
/// guest in front gets each change.
pub fn change_modifiers(drag: bool) {
    let held = crate::input::held_modifiers();
    let focused = V2_HOST_WINDOWS.lock().focused;
    if let Some(host_id) = focused {
        v2_key(host_id, false, |keys| keys.hold(held, drag));
    }
    let mut wake = false;
    for w in &mut windows().items {
        wake |= w.hold_modifiers(drag && w.focused && focused.is_none());
    }
    if wake {
        wake_guests();
    }
}

/// Routes a pointer event from Cranpose directly to v2 window `host_id`.
pub fn pointer_v2(host_id: HostWindowId, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut modal_redirect: Option<HostWindowId> = None;
    let dims = {
        let mut st = V2_HOST_WINDOWS.lock();
        if matches!(
            kind,
            PointerEventKind::Down | PointerEventKind::ButtonDown(_)
        ) {
            let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, host_id)
            });
            if eff != host_id {
                modal_redirect = Some(eff);
                st.pending_raise = Some(eff);
            }
        }
        st.windows.iter().find(|w| w.host_id == host_id).map(|w| {
            let chrome = w.bar();
            (
                w.rect.w.max(1.0),
                (w.rect.h - chrome).max(1.0),
                w.frame_geom_w.max(1),
                w.frame_geom_h.max(1),
            )
        })
    };
    if let Some(modal_child) = modal_redirect {
        set_v2_focus(Some(modal_child));
        return;
    }
    let Some((vw, vh, fw, fh)) = dims else {
        return;
    };
    let btn_bit_pressed = match kind {
        PointerEventKind::Down => Some((0u8, true)),
        PointerEventKind::Up => Some((0u8, false)),
        PointerEventKind::ButtonDown(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            true,
        )),
        PointerEventKind::ButtonUp(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            false,
        )),
        _ => None,
    };
    if let Some((btn_bit, pressed)) = btn_bit_pressed {
        let (has_grab, inside_grab) = {
            let st = V2_HOST_WINDOWS.lock();
            let any = st
                .windows
                .iter()
                .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
            let inside = st.windows.iter().any(|w| {
                w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input
            });
            (any, inside)
        };
        match GRAB_DISMISS_GATE
            .lock()
            .on_button(btn_bit, pressed, has_grab, inside_grab)
        {
            GrabDismissOutcome::DismissAndConsumePress => {
                let _ = dismiss_grabbing_v2_popups(Some(host_id));
                return;
            }
            GrabDismissOutcome::ConsumeRelease => return,
            GrabDismissOutcome::Dispatch => {}
        }
        if pressed {
            set_v2_focus(Some(host_id));
        }
    }
    if matches!(kind, PointerEventKind::Cancel) {
        let _ = push_v2_event_by_host_id(host_id, POINTER_LEAVE, 0, 0, 0);
        return;
    }
    let x = ((pos.x.max(0.0) * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((pos.y.max(0.0) * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    let button = match kind {
        PointerEventKind::Down => Some((PointerButtonCode::Primary.linux_code(), 1)),
        PointerEventKind::Up => Some((PointerButtonCode::Primary.linux_code(), 0)),
        PointerEventKind::ButtonDown(btn) => Some((pointer_button_linux_code(btn), 1)),
        PointerEventKind::ButtonUp(btn) => Some((pointer_button_linux_code(btn), 0)),
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    let needs_modifiers = kind == PointerEventKind::Scroll || matches!(button, Some((_, 1)));
    if needs_modifiers && V2_HOST_WINDOWS.lock().focused == Some(host_id) {
        v2_key(host_id, false, |keys| {
            keys.hold(crate::input::held_modifiers(), true)
        });
    }
    let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    if kind == PointerEventKind::Scroll {
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count.clamp(1, 32), 0);
            }
        }
    }
    if let Some((btn_code, pressed)) = button {
        let _ = push_v2_event_by_host_id(host_id, BUTTON, btn_code, pressed, 0);
    }
}
