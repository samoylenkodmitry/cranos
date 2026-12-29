use core::sync::atomic::Ordering;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::{
    resolve_v2_focus_after_sync_nodes, topmost_v2_window_nodes,
};
use cranos_runtime::surface::FOCUS;

use crate::desktop::AppId;
use crate::live_window::{
    DEDICATED_GUEST_WINDOW_STATE, LAST_RECOVERY_UI_REV, PENDING_GUEST_RAISE, V2_HOST_WINDOWS,
    focus_v2_window, push_v2_event_by_host_id, windows, with_v2_focus_nodes,
};
use crate::ui::UiShared;

pub(in crate::live_window) fn reconcile_recovery_desktop_transition(s: &mut UiShared) -> bool {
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
