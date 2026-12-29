use super::super::*;
use crate::desktop::{MIN_WIN_H, MIN_WIN_W, TOP_BAR_H, WinRect};
use cranos_runtime::focus_contract::{HostWindowId, WindowKind};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    is_last_window_nodes, resolve_blocking_modal_nodes,
};
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{Binding, FOCUS, RESIZE};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, STATE_ACTIVATED, STATE_FULLSCREEN, STATE_MAXIMIZED,
};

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

pub(in crate::live_window) fn v2_state_flags(w: &V2HostWindow, focused: bool) -> u64 {
    (if focused { STATE_ACTIVATED } else { 0 })
        | (if w.maximized { STATE_MAXIMIZED } else { 0 })
        | (if w.fullscreen { STATE_FULLSCREEN } else { 0 })
}

pub(in crate::live_window) fn restore_window_from_fullscreen(w: &mut V2HostWindow) {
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
